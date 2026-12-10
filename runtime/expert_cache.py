# Created by hanjunyi
"""Complete routed experts in per-layer HBM slots; shared experts are not here."""
import time
import numpy as np
from runtime.expert_policy import ExpertPolicy
from runtime.expert_store import ExpertStore


class ExpertCache:
    def __init__(self, assets, board, base, slots=24, kind='decay_lfu', horizon=16, layers=40, prefix='block00', pool=None):
        self.board=board;self.base=base;self.slots=slots;self.layers=layers
        self.pool=list(pool) if pool is not None else None
        sizes=[assets.manifest['weights'][prefix+'.mlp.experts.0.'+p]['bytes_per_port']
               for p in ['gate_proj','up_proj','down_proj']]
        self.sizes=sizes;self.offsets=[0,sizes[0],sizes[0]+sizes[1]]
        self.stride=(sum(sizes)+4095)//4096*4096
        self.staging=base+layers*slots*self.stride;self.end=self.staging+8*self.stride
        if self.end>0x0d000000:raise MemoryError('Expert cache exceeds reserved HBM budget')
        self.slots_by_layer=self.pool or [slots]*layers
        if len(self.slots_by_layer)!=layers or sum(self.slots_by_layer)>layers*slots:
            raise ValueError('Invalid expert cache pool plan')
        self.cumulative=[];total=0
        for count in self.slots_by_layer:self.cumulative.append(total);total+=count
        self.policy=ExpertPolicy(self.slots_by_layer,kind,horizon,layers=layers);self.store=ExpertStore(assets,self.stride,layers=layers,prefix=prefix)
        self.staging_slot=self.policy.slots
        self.events=[];self.poisoned=False;self.phase='decode';self.position=0
        self.stats={'expert_hits':0,'expert_misses':0,'evictions':0,'bypasses':0,
                    'upload_bytes':0,'dma_groups':0,'prefill_unique_experts':0,
                    'verify_calls':0,'verify_slots':0,'verify_bytes':0,'verify_mismatches':0}
        # 30b QWEN3_EXPERT_CACHE_VERIFY analogue: bounded readback of resident
        # cache slots against the indexed SSD records, for the first N loads.
        self.verify_limit=0;self.verify_calls=0
    def close(self):self.store.close()
    def address(self,layer,slot):
        # Bypass/staging slots are numbered from the configured budget (self.slots).
        if slot>=self.staging_slot:return self.staging+(slot-self.staging_slot)*self.stride
        return self.base+(self.cumulative[layer]+slot)*self.stride
    def _upload(self,layer,records):
        records=sorted(records,key=lambda x:self.address(layer,x[1]))
        for start in range(0,len(records),8):
            batch=records[start:start+8];data=self.store.read(layer,[r[0] for r in batch])
            first=0
            while first<len(batch):
                end=first+1
                while end<len(batch) and self.address(layer,batch[end][1])==self.address(layer,batch[end-1][1])+self.stride:end+=1
                block=data[:,first:end].reshape(32,(end-first)*self.stride)
                self.board.upload_aligned(block,self.address(layer,batch[first][1]))
                self.stats['upload_bytes']+=block.nbytes;self.stats['dma_groups']+=1;first=end
    def verify(self,layer,slots,reader=None):
        """Read back HBM cache slots and compare with the packed SSD records.

        Pure diagnostic: no silent fallback, no policy mutation. A mismatch
        poisons the session. `slots` maps expert id -> slot index.
        """
        if self.poisoned:raise RuntimeError('Expert cache invalid after failed I/O')
        read=(reader or (lambda local,n:self.board.read_ports(local,n)))
        checked=0;mismatched=0;first=None;checked_bytes=0
        for expert,slot in sorted(slots.items(),key=lambda kv:self.address(layer,kv[1])):
            expected=np.ascontiguousarray(self.store.read(layer,[int(expert)])[:,0,:self.store.record_bytes]).copy()
            actual=read(self.address(layer,int(slot)),self.stride)
            got=np.asarray(actual,dtype=np.uint8).reshape(32,self.stride)[:,:self.store.record_bytes]
            checked_bytes+=got.nbytes
            if not np.array_equal(got,expected):
                mismatched+=1
                if first is None:
                    diff=np.flatnonzero(np.any(got!=expected,axis=0))
                    first={'expert':int(expert),'slot':int(slot),'byte_offset':int(diff[0]) if diff.size else None}
            checked+=1
        self.stats['verify_calls']+=1;self.stats['verify_slots']+=checked
        self.stats['verify_bytes']+=checked_bytes;self.stats['verify_mismatches']+=mismatched
        result={'layer':layer,'checked_slots':checked,'mismatched_slots':mismatched,
                'bytes_checked':checked_bytes,'first_mismatch':first}
        if mismatched:self.poisoned=True;raise RuntimeError('Expert cache slot verify failed: '+str(result))
        return result
    def load(self,layer,ids):
        if self.poisoned:raise RuntimeError('Expert cache invalid after failed I/O')
        plan=self.policy.begin(layer,ids);tick=time.perf_counter()
        read_before=self.store.stats.copy();upload_before=self.stats['upload_bytes'];groups_before=self.stats['dma_groups']
        try:
            self._upload(layer,[(m.expert,m.slot) for m in plan.misses])
            self.policy.commit(plan)
        except BaseException:
            self.policy.abort(plan);self.poisoned=True;raise
        self.stats['expert_hits']+=plan.hits;self.stats['expert_misses']+=len(plan.misses)
        self.stats['evictions']+=plan.evictions;self.stats['bypasses']+=plan.bypasses
        self.events.append(dict(phase=self.phase,position=self.position,layer=layer,ids=list(plan.ids),
            hits=plan.hits,misses=len(plan.misses),evictions=plan.evictions,bypasses=plan.bypasses,
            read_bytes=self.store.stats['read_bytes']-read_before['read_bytes'],
            read_s=self.store.stats['read_s']-read_before['read_s'],
            upload_bytes=self.stats['upload_bytes']-upload_before,dma_groups=self.stats['dma_groups']-groups_before,
            seconds=time.perf_counter()-tick))
        addresses={e:self.address(layer,s) for e,s in plan.slots.items()}
        if self.verify_calls<self.verify_limit:
            self.verify_calls+=1
            self.verify(layer,{e:plan.slots[e] for e in plan.ids if e in plan.slots})
        return addresses
    def prefill(self,layer,routes,execute,execute_many=None):
        """Policy follows token order; each union expert is physically executed once.

        Resident experts execute first; then final cache residents; then bypass
        experts in staging. Publish policy only after all loads/executions succeed.
        """
        if self.poisoned:raise RuntimeError('Expert cache failed')
        read_before=self.store.stats.copy();upload_before=self.stats['upload_bytes'];groups_before=self.stats['dma_groups']
        candidate=self.policy.clone();plans=[]
        for ids in routes:
            plan=candidate.begin(layer,ids);plans.append(plan);candidate.commit(plan)
        before=self.policy.resident(layer);after=candidate.resident(layer)
        needed={int(e) for ids in routes for e in ids};computed=set()
        def compute(records):
            # Synchronous: all consumers finish before any slot in this group is
            # replaced. Publish computed IDs only after the whole group succeeds.
            if not records:return
            if execute_many is not None:execute_many(records)
            else:
                for e,address in records:execute(e,address)
            computed.update(e for e,address in records)
        try:
            compute([(e,self.address(layer,slot)) for slot,e in enumerate(before) if e in needed])
            loads=[(e,s) for s,e in enumerate(after) if e>=0 and before[s]!=e]
            self._upload(layer,loads)
            compute([(e,self.address(layer,slot)) for slot,e in enumerate(after)
                     if e in needed and e not in computed])
            missing=sorted(needed-computed)
            for first in range(0,len(missing),8):
                batch=missing[first:first+8];self._upload(layer,[(e,self.staging_slot+i) for i,e in enumerate(batch)])
                compute([(e,self.address(layer,self.staging_slot+i)) for i,e in enumerate(batch)])
            if computed!=needed:raise RuntimeError('Grouped prefill omitted an expert')
        except BaseException:self.poisoned=True;raise
        self.policy=candidate;self.stats['prefill_unique_experts']+=len(needed)
        for offset,plan in enumerate(plans):
            self.stats['expert_hits']+=plan.hits;self.stats['expert_misses']+=len(plan.misses)
            self.stats['evictions']+=plan.evictions;self.stats['bypasses']+=plan.bypasses
            self.events.append(dict(phase='prefill',position=self.position+offset,layer=layer,
                ids=list(plan.ids),hits=plan.hits,misses=len(plan.misses),evictions=plan.evictions,
                bypasses=plan.bypasses,policy_replay=True,
                physical_read_bytes=(self.store.stats['read_bytes']-read_before['read_bytes']) if offset==0 else 0,
                physical_upload_bytes=(self.stats['upload_bytes']-upload_before) if offset==0 else 0,
                physical_dma_groups=(self.stats['dma_groups']-groups_before) if offset==0 else 0,
                group_unique_experts=len(needed) if offset==0 else 0))
