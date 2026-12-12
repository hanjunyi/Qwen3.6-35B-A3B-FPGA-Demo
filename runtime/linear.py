# Created by hanjunyi
"""Resident non-routed/shared weights and transactional routed-expert cache."""
import os
import time
import numpy as np
from runtime.layout import identity_bn
from runtime.expert_cache import ExpertCache


class CPULinear:
    def __init__(self,assets):
        self.assets=assets;self.stats={'calls':0,'math_s':0.}
    def __call__(self,name,x,chin,chout,row_start=0,rows=None):
        x=np.asarray(x,dtype=np.float16).astype(np.float32)
        weight=self.assets.dequant(name,chin,chout,row_start,rows)
        tick=time.perf_counter();out=weight@x
        self.stats['math_s']+=time.perf_counter()-tick;self.stats['calls']+=1
        return out.astype(np.float16).astype(np.float32)
    def group(self,graph,x,projections):
        return [self(name,x,i,o) for name,i,o in projections]
    def begin_experts(self,layer,ids):pass
    def bind_expert(self,layer,expert,address):pass
    def prefill_experts(self,layer,routes,execute):
        for expert in sorted({int(e) for ids in routes for e in ids}):execute(expert,None)
    def close(self):pass


class FPGALinear:
    def __init__(self,assets,board,slots=24,policy='decay_lfu',horizon=16,c1_fused=False,mtp_assets=None,npu_act=False,pool=None,resident_chain=False,resident_prefill=False,resident_reuse=False,resident_fast=False):
        self.assets,self.board=assets,board;self.resident={};self.bn={};self.active={}
        if npu_act:
            from runtime.moe_act import MoeAct,verify_moe_act_manifest
            verify_moe_act_manifest()
            self.act=MoeAct(board)
        if resident_chain:
            from runtime.moe_resident import MoeResident,verify_moe_resident_manifest
            verify_moe_resident_manifest()
            self.moe_chain=MoeResident(self,prefill_enabled=resident_prefill,reuse=resident_reuse,fast=resident_fast)

        self.c1_fused=c1_fused;self.c1_expanded={}
        self.stats={'calls':0,'resident_bytes':0,'resident_load_s':0.,'subgraphs':0}
        cursor=0x00100000
        # Routed experts alone are evictable. Shared experts, router and complete
        # LM head are resident, never compete with routed cache entries.
        for name,info in assets.manifest['weights'].items():
            if '.experts.' in name or '.conv1d' in name or '.shared_expert_gate' in name:continue
            cursor=(cursor+4095)//4096*4096;self.resident[name]=cursor
            cursor+=info['bytes_per_port']
        if c1_fused:
            from runtime.layout import packed_weight_bytes
            for layer,kind in enumerate(assets.config['layer_types']):
                if kind!='linear_attention':continue
                name=f'block{layer:02d}.linear_attn.out_proj'
                cursor=(cursor+4095)//4096*4096
                self.c1_expanded[name]=cursor
                cursor+=packed_weight_bytes(2048,16384)
        cache_base=(cursor+4095)//4096*4096
        expert_bytes=sum(assets.manifest['weights']['block00.mlp.experts.0.'+p]['bytes_per_port']
                         for p in ['gate_proj','up_proj','down_proj'])
        expert_stride=(expert_bytes+4095)//4096*4096
        # Routed-expert cache capacity is computed from the current HBM layout,
        # never hard-coded. Layout (all values are per-port local bytes):
        #   0x00100000 .. cache_base : resident weights (non-routed projections,
        #                              router, shared experts, full LM head,
        #                              optional c1_expanded out weights)
        #   cache_base .. staging    : 40 layers * slots_per_layer * expert_stride
        #   staging    .. +8*stride : 8 global bypass/staging expert slots
        #   mtp_start  .. mtp_end   : MTP resident/cache reservation (if enabled)
        #   0x0d000000 ..           : reserved BN/ACT tables and C-state
        # Formula:
        #   max_slots = (0x0d000000 - cache_base - 8*expert_stride - mtp_bytes)
        #               // (40 * expert_stride)
        # where expert_stride = align4096(sum(gate_proj, up_proj, down_proj
        # bytes_per_port of block00.mlp.experts.0)). Thus enabling MTP (mtp_bytes
        # from mtp_reservation) or c1-fused (larger cache_base) lowers the cap;
        # --no-mtp with this asset set yields 86, MTP on yields 85.
        mtp_bytes=0
        if mtp_assets is not None:
            from runtime.mtp_assets import mtp_reservation
            _,_,mtp_bytes=mtp_reservation(mtp_assets,0)
        self.max_slots=(0x0d000000-cache_base-8*expert_stride-mtp_bytes)//(40*expert_stride)
        if not 8<=slots<=self.max_slots:
            raise ValueError(f'--expert-slots must be8..{self.max_slots} for the current HBM layout')
        self.cache=ExpertCache(assets,board,cache_base,slots,policy,horizon,pool=pool)
        tick=time.perf_counter()
        try:
            for name,address in self.resident.items():
                info=assets.manifest['weights'][name];packed=assets.packed(name,info['chin'],info['chout'])
                self.board.upload(packed,address);self.stats['resident_bytes']+=packed.nbytes
            if c1_fused:
                from runtime.layout import pack_weight
                from pathlib import Path
                derived=assets.root/'derived_c1';derived.mkdir(exist_ok=True)
                for name,address in self.c1_expanded.items():
                    file=derived/(name+'.expanded.hbm.bin')
                    metadata=file.with_suffix('.json')
                    import json
                    source=assets.root/assets.manifest['weights'][name]['path']
                    signature={'created_by':'hanjunyi','format':'c1-head128-to512-v1',
                               'source_record':assets.manifest['weights'][name],
                               'source_bytes':source.stat().st_size,'source_mtime_ns':source.stat().st_mtime_ns}
                    size=540672
                    valid_metadata=metadata.exists() and json.loads(metadata.read_text())==signature
                    if not file.exists() or file.stat().st_size!=32*size or not valid_metadata:
                        q,s=assets.source(name,4096,2048)
                        expanded=np.zeros((2048,16384),dtype=np.int8)
                        scales=np.zeros((2048,128),dtype=np.float16)
                        for h in range(32):
                            expanded[:,h*512:h*512+128]=q[:,h*128:(h+1)*128]
                            scales[:,h*4]=s[:,h]
                        temporary=file.with_suffix('.tmp')
                        pack_weight(expanded,scales).tofile(temporary)
                        temporary.replace(file)
                        metadata.write_text(json.dumps(signature,indent=2)+'\n')
                    packed=np.memmap(file,dtype=np.uint8,mode='r',shape=(32,size))
                    self.board.upload(packed,address);self.stats['resident_bytes']+=packed.nbytes
        except BaseException:self.cache.close();raise
        self.stats['resident_load_s']=time.perf_counter()-tick
        self.layout={'resident_start':0x00100000,'resident_end':cursor,'expert_cache_base':cache_base,
                     'expert_slots_per_layer':slots,'max_expert_slots_per_layer':self.max_slots,'expert_slot_bytes_per_port':self.cache.stride,
                     'staging_base':self.cache.staging,'cache_end':self.cache.end,'scratch_base':0x0e000000,
                     'shared_experts':'resident; always executed; never routed/evicted','policy':policy,
                     'expert_pool_plan':self.cache.slots_by_layer}
        if mtp_assets is not None:
            self.layout['mtp_start']=self.cache.end
            self.layout['mtp_end']=self.cache.end+mtp_bytes
            if self.layout['mtp_end']>0x0d000000:raise MemoryError('MTP/expert HBM budget overflow')

    def argmax(self,x,read_logits=False):
        data,factor=self._scaled(x)
        token,logits=self.board.lm_head(data,self.resident['lm_head'],self._bn(248320),read_logits)
        self.stats['hardware_argmax_calls']=self.stats.get('hardware_argmax_calls',0)+1
        return token,None if logits is None else (logits/factor).astype(np.float16).astype(np.float32)

    def expert_fused(self,x,prefix):
        # SiLU is nonlinear: do not apply the normal projection input scaling
        # across gate->activation. The graph executes true input values.
        if not hasattr(self,'silu_lut'):
            wt=[0x0000,0x94e9,0xa42a,0xaa55,0xadf1,0xa7ce,0x2d4c,0x3375,0x365f,0x38bc,0x3a56,0x3bbf,0x3c5b,0x3c22,0x3c04,0x3c00]
            bias=[0x0000,0xa2a9,0xaf46,0xb459,0xb6c3,0xb517,0xb1e1,0xac88,0x9ffa,0x9ceb,0xad67,0xb387,0xb69e,0xb27d,0xa847,0x0000]
            regions=[0xca00,0xc6ae,0xc4c3,0xc2f3,0xbeb4,0xbcbf,0xba02,0xb61b,0xa3e7,0x365c,0x3ad7,0x3de8,0x438d,0x45b0,0x4900,0x0000]
            table=np.zeros(128,dtype=np.uint8);table[:96]=np.array(wt+bias+regions,dtype='<u2').view(np.uint8)
            self.silu_lut=0x0d800000;self.board._dma(0,self.silu_lut,data=table)
        params=[self._weight(prefix+'.gate_proj',2048,512),self._bn(512),self.silu_lut,
                self._weight(prefix+'.up_proj',2048,512),self._bn(512),
                self._weight(prefix+'.down_proj',512,2048),self._bn(2048)]
        out=self.board.expert_fused(np.asarray(x,dtype=np.float16).astype(np.float32),params)
        self.stats['fused_expert_calls']=self.stats.get('fused_expert_calls',0)+1
        return out

    def expert_batch(self,inputs,prefixes,common_input=False):
        if hasattr(self,'moe_chain'):
            chain=self.moe_chain.apply(inputs,prefixes,common_input)
            if chain is not None:return chain
        """Identical scaling/FP16 boundaries to group()+down(), fewer DMA calls.

        Caller pins every routed prefix before invoking this synchronous batch.
        shared expert is resident and may be the last item. No cache mutation
        occurs between gate/up and down; original rank accumulation stays host.
        """
        count=len(prefixes)
        if not 1<=count<=128:raise ValueError('Expert batch size must be1..128')
        x=np.asarray(inputs,dtype=np.float16).astype(np.float32)
        if common_input:
            data,factor=self._scaled(x.reshape(2048));factors=np.full(count,factor,np.float32)
        else:
            x=x.reshape(count,2048);scaled=[self._scaled(row) for row in x]
            data=np.stack([d for d,f in scaled]);factors=np.array([f for d,f in scaled],np.float32)
        params=[[self._weight(p+'.gate_proj',2048,512),self._bn(512),
                 self._weight(p+'.up_proj',2048,512),self._bn(512)] for p in prefixes]
        products,factors=self._expert_products(data,params,factors,common_input)
        down=[[self._weight(p+'.down_proj',512,2048),self._bn(2048)] for p in prefixes]
        results=self.board.moe_down_batch(products,down)
        self.stats['calls']+=3*count
        self.stats['moe_batch_experts']=self.stats.get('moe_batch_experts',0)+count
        output=(results/factors[:,None]).astype(np.float16).astype(np.float32)
        if not np.isfinite(output).all():
            self.board.poisoned=True
            raise ValueError('Nonfinite MoE batch result after inverse scaling')
        return output

    def _expert_products(self,data,params,factors,common_input):
        from runtime.cpu_math import silu
        pairs=self.board.moe_gate_up_batch(data,params,common_input)
        pairs=(pairs/factors[:,None,None]).astype(np.float16).astype(np.float32)
        products=(self.act.apply(pairs[:,0],pairs[:,1]) if hasattr(self,'act')
                  else silu(pairs[:,0])*pairs[:,1])
        scaled=[self._scaled(row) for row in products]
        return np.stack([d for d,f in scaled]),np.array([f for d,f in scaled],np.float32)

    def prepare_moe_device(self):
        from runtime.moe_bn import RoutingBN
        if not hasattr(self,'routing_bn'):self.routing_bn=RoutingBN(self.board)

    def expert_device_sum(self,inputs,prefixes,weights):
        """Old BN route+device sum semantics, explicitly approximate.

        Eight ranked routed prefixes + shared prefix, CPU activation unchanged.
        One scaled-input upload/read pair, then weighted down and7device adds.
        Shared output separately returned: scalar gate/final residual remain host.
        """
        from runtime.moe_bn import scaled_route_gains
        if len(prefixes)!=9 or np.asarray(weights).shape!=(8,):raise ValueError('Device sum requiresTop8+shared')
        self.prepare_moe_device()
        data,factor=self._scaled(np.asarray(inputs).reshape(2048))
        params=[[self._weight(p+'.gate_proj',2048,512),self._bn(512),
                 self._weight(p+'.up_proj',2048,512),self._bn(512)] for p in prefixes]
        products,factors=self._expert_products(data,params,np.full(9,factor,np.float32),True)
        # Keep outputs amplified throughout device accumulation. Putting1/factor
        # into BN made tiny weighted outputs lose precision in hardware. Common
        # binary scale bounds every product input to the existing max~4 range.
        common=float(np.min(factors))
        products=products*(common/factors[:,None])
        gains=scaled_route_gains(np.r_[np.asarray(weights,dtype=np.float32),np.float32(1)],np.ones(9,np.float32))
        bn=self.routing_bn.addresses(gains)
        down=[[self._weight(p+'.down_proj',512,2048),address] for p,address in zip(prefixes,bn)]
        result=self.board.moe_down_sum(products,down)
        self.stats['calls']+=27
        self.stats['moe_device_sum_calls']=self.stats.get('moe_device_sum_calls',0)+1
        routed=result[0]/common;shared=(result[1]/common).astype(np.float16).astype(np.float32)
        if not np.isfinite(routed).all() or not np.isfinite(shared).all():
            self.board.poisoned=True
            raise ValueError('Nonfinite device MoE after inverse scaling')
        return routed,shared

    def close(self):self.cache.close()
    def begin_experts(self,layer,ids):
        self.active=self.cache.load(layer,ids);self.active_layer=layer
    def bind_expert(self,layer,expert,address):
        self.active_layer=layer;self.active={int(expert):address}
    def prefill_experts(self,layer,routes,execute):self.cache.prefill(layer,routes,execute)
    def prefill_expert_groups(self,layer,routes,execute_many):
        def run(records):
            self.active_layer=layer;self.active=dict(records)
            execute_many(records)
        self.cache.prefill(layer,routes,None,execute_many=run)
    def _weight(self,name,chin,chout,row_start=0,rows=None):
        if '.experts.' in name:
            pieces=name.split('.');layer=int(pieces[0][5:]);expert=int(pieces[3])
            if layer!=self.active_layer or expert not in self.active:raise RuntimeError('Expert not pinned/loaded')
            suffix=pieces[4];offset=self.cache.offsets[['gate_proj','up_proj','down_proj'].index(suffix)]
            return self.active[expert]+offset
        address=self.resident[name]
        if row_start:
            info=self.assets.manifest['weights'][name]
            record=info['bytes_per_port']//((chout+31)//32)
            address+=(row_start//32)*record
        return address
    def _bn(self,chout):
        if chout not in self.bn:
            address=0x0d100000+chout*4
            self.board.upload(identity_bn(chout),address);self.bn[chout]=address
        return self.bn[chout]
    @staticmethod
    def _scaled(x):
        x=np.asarray(x,dtype=np.float16).astype(np.float32);maximum=float(np.max(np.abs(x)))
        shift=0 if maximum==0 else int(np.clip(np.floor(np.log2(4./maximum)),-8,12))
        factor=float(2.**shift);return x*factor,factor
    def __call__(self,name,x,chin,chout,row_start=0,rows=None):
        rows=chout-row_start if rows is None else rows
        address=self._weight(name,chin,chout,row_start,rows);data,factor=self._scaled(x)
        result=self.board.mvm(data,chin,rows,address,bn_addr=self._bn(rows),load_bn=False)/factor
        self.stats['calls']+=1;return result.astype(np.float16).astype(np.float32)
    def group(self,graph,x,projections):
        addresses=[]
        for name,i,o in projections:addresses.extend([self._weight(name,i,o),self._bn(o)])
        data,factor=self._scaled(x);results=self.board.run_graph(graph,data,addresses)
        self.stats['calls']+=len(projections);self.stats['subgraphs']+=1
        return [(r/factor).astype(np.float16).astype(np.float32) for r in results]
