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
    def __init__(self,assets,board,slots=24,policy='decay_lfu',horizon=16):
        self.assets,self.board=assets,board;self.resident={};self.bn={};self.active={}
        self.stats={'calls':0,'resident_bytes':0,'resident_load_s':0.,'subgraphs':0}
        cursor=0x00100000
        # Routed experts alone are evictable. Shared experts, router and complete
        # LM head are resident, never compete with routed cache entries.
        for name,info in assets.manifest['weights'].items():
            if '.experts.' in name or '.conv1d' in name or '.shared_expert_gate' in name:continue
            cursor=(cursor+4095)//4096*4096;self.resident[name]=cursor
            cursor+=info['bytes_per_port']
        cache_base=(cursor+4095)//4096*4096
        self.cache=ExpertCache(assets,board,cache_base,slots,policy,horizon)
        tick=time.perf_counter()
        try:
            for name,address in self.resident.items():
                info=assets.manifest['weights'][name];packed=assets.packed(name,info['chin'],info['chout'])
                self.board.upload(packed,address);self.stats['resident_bytes']+=packed.nbytes
        except BaseException:self.cache.close();raise
        self.stats['resident_load_s']=time.perf_counter()-tick
        self.layout={'resident_start':0x00100000,'resident_end':cursor,'expert_cache_base':cache_base,
                     'expert_slots_per_layer':slots,'expert_slot_bytes_per_port':self.cache.stride,
                     'staging_base':self.cache.staging,'cache_end':self.cache.end,'scratch_base':0x0e000000,
                     'shared_experts':'resident; always executed; never routed/evicted','policy':policy}

    def close(self):self.cache.close()
    def begin_experts(self,layer,ids):
        self.active=self.cache.load(layer,ids);self.active_layer=layer
    def bind_expert(self,layer,expert,address):
        self.active_layer=layer;self.active={int(expert):address}
    def prefill_experts(self,layer,routes,execute):self.cache.prefill(layer,routes,execute)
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
