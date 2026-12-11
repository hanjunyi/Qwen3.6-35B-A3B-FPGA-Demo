# Created by hanjunyi
"""Scheme A host control joins real backend.build subgraphs at CPU boundaries.

No JSON node interpreter/callback framework. Each group executes its compiled
NPU model_run, while this readable host flow owns GDN state, KV and routing.
"""
import json
from pathlib import Path
import time
import numpy as np
from runtime.cpu_math import rms_norm,silu,sigmoid,top8
from runtime.ln import parse_ln_cpu_layers, DeviceRMSNorm, cpu_ln_selected

ROOT=Path(__file__).resolve().parents[1]


class Decoder:
    def __init__(self,assets,linear,layers=None,max_tokens=2048,fused_experts=False,gdn_backend='numpy',moe_backend='serial',moe_prefill_groups=False,attention_backend='cpu',ln_cpu_layers=None,fa_offload=False,moe_merge=False,fa_resident=False):
        self.assets,self.linear=assets,linear;self.fused_experts=fused_experts
        if attention_backend not in ('cpu','device'):raise ValueError('Unsupported attention backend')
        if attention_backend=='device' and (not hasattr(linear,'board') or not hasattr(linear,'_weight')):
            raise ValueError('NPU attention requires native FPGA provider')
        self.attention_backend=attention_backend
        self.fa_offload=bool(fa_offload)
        self.fa_resident_chain=None
        if fa_resident:
            from runtime.fa_resident import FAResident,verify_fa_gate_manifest
            verify_fa_gate_manifest()
            self.fa_resident_chain=FAResident(linear.board)
        self.moe_merge=bool(moe_merge)
        self.merge=None
        if self.moe_merge:
            if not hasattr(linear,'board'):raise ValueError('NPU MoE merge requires FPGA native I/O')
            from runtime.moe_merge import MoeMerge,verify_moe_merge_manifest
            verify_moe_merge_manifest()
            self.merge=MoeMerge(linear.board)
        if self.fa_offload and attention_backend!='device':
            raise ValueError('FA NPU arithmetic offload requires --attention-backend device')
        self.offload=None
        if self.fa_offload:
            from runtime.fa_offload import FAOffload,verify_fa_offload_manifest
            verify_fa_offload_manifest()
            self.offload=FAOffload(linear.board)
        self.ln_cpu_layers=parse_ln_cpu_layers(ln_cpu_layers)
        self.ln_device=DeviceRMSNorm(linear.board) if hasattr(linear,'board') else None
        if moe_prefill_groups and (moe_backend!='batch' or not hasattr(linear,'prefill_expert_groups')):
            raise ValueError('Cross-expert prefill groups require native batch provider')
        self.moe_prefill_groups=moe_prefill_groups
        if moe_backend not in ('serial','batch','device'):raise ValueError('Unsupported MoE backend')
        if moe_backend in ('batch','device') and (fused_experts or not hasattr(linear,'expert_batch')):
            raise ValueError('Batch MoE requires native FPGA provider and excludes approximate fused experts')
        self.moe_backend=moe_backend
        if moe_backend=='device':linear.prepare_moe_device()
        if gdn_backend not in ('numpy','cpp','c1','c1-fused','c-hybrid','c-full','c-hybrid-stage','c-full-stage','c-k-narrow','c-k-multihead'):raise ValueError('Unsupported GDN backend')
        self.gdn_backend=gdn_backend
        self.layers=list(range(40)) if layers is None else list(layers)
        manifest=json.loads((ROOT/'generated/model_manifest.json').read_text())
        if manifest['config']!=assets.config:raise ValueError('Header/asset configuration mismatch')
        if len(self.layers)!=len(set(self.layers)) or any(not 0<=l<40 for l in self.layers):
            raise ValueError('Decoder layers must be distinct valid IDs')
        self.mixers={}
        try:
            self._create_mixers(assets,linear,max_tokens,gdn_backend,attention_backend)
        except BaseException:
            self.close()
            raise
        self.position=0;self.last_routes={};self.stats={'cpu_math_s':0.,'tokens':0}
        # Engineering5-style generation tickets for the non-AUX part of fixed
        # chunk prefill: pure host accounting of GDN/KV chronology, no compute.
        self.ticket_generation=0;self.tickets=[]
    def _ticket(self,kind,layer,start,count):
        self.tickets.append({'sequence':len(self.tickets),'generation':self.ticket_generation,
            'kind':kind,'layer':layer,'start':start,'count':count,
            'gdn_backend':self.gdn_backend,'attention_backend':self.attention_backend})
    def ticket_report(self):
        from runtime.ticket_audit import audit_tickets
        return audit_tickets(self.tickets,self.ticket_generation)

    def _create_mixers(self,assets,linear,max_tokens,gdn_backend,attention_backend='cpu'):
        for layer in self.layers:
            if assets.config['layer_types'][layer]!='linear_attention':
                if attention_backend=='device':
                    from runtime.fa import DeviceFullAttention
                    p=f'block{layer:02d}.self_attn'
                    self.mixers[layer]=DeviceFullAttention(linear,layer,
                        assets.norm(p+'.q_norm',256),assets.norm(p+'.k_norm',256),max_tokens,
                        ln_cpu_layers=self.ln_cpu_layers,npu_offload=self.fa_offload,
                        offload=self.offload,fa_resident=self.fa_resident_chain)
                else:
                    self.mixers[layer]=assets.attention(layer,max_tokens)
            elif gdn_backend=='numpy':self.mixers[layer]=assets.gdn(layer)
            else:
                p=f'block{layer:02d}.linear_attn'
                args=(assets.dequant(p+'.conv1d',4,8192),assets.params[f'layer{layer}.A_log'],
                      assets.params[f'layer{layer}.dt_bias'],assets.norm(p+'.norm',128))
                if gdn_backend=='cpp':
                    from runtime.cpp_math import NativeGDN
                    self.mixers[layer]=NativeGDN(*args)
                elif gdn_backend in ('c-hybrid','c-full','c-hybrid-stage','c-full-stage','c-k-narrow','c-k-multihead'):
                    if not hasattr(linear,'board'):raise ValueError('C device backend requires FPGA')
                    if gdn_backend=='c-k-multihead':
                        from runtime.gdn_km import MultiHeadKStageFullGDN
                        implementation=MultiHeadKStageFullGDN
                    elif gdn_backend=='c-k-narrow':
                        from runtime.gdn_kn import KStageFullGDN
                        implementation=KStageFullGDN
                    elif gdn_backend.endswith('-stage'):
                        from runtime.gdn_stage import StageHybridGDN,StageFullGDN
                        implementation=StageFullGDN if gdn_backend=='c-full-stage' else StageHybridGDN
                    elif gdn_backend=='c-full':
                        from runtime.c_full import FullDeviceGDN
                        implementation=FullDeviceGDN
                    else:
                        from runtime.c_state import DeviceGDN
                        implementation=DeviceGDN
                    self.mixers[layer]=implementation(linear,layer,*args)
                else:
                    if not hasattr(linear,'board'):raise ValueError('C1 requires FPGA backend')
                    from runtime.c1_math import C1GDN
                    self.mixers[layer]=C1GDN(linear.board,layer,*args,provider=linear if gdn_backend=='c1-fused' else None)

    def close(self):
        for mixer in self.mixers.values():
            if hasattr(mixer,'close'):mixer.close()

    def _ln(self,hidden,name,layer=None):
        """CPU LN only for selected layers (QWEN3_LN_CPU_LAYERS); NPU otherwise.

        The generated q36_ln graph handles one 2048-vector per start, so a
        (tokens,2048) prefill batch is normalized row by row.
        """
        gain=self.assets.norm(name,2048)
        if self.ln_device is None or (layer is not None and cpu_ln_selected(layer,self.ln_cpu_layers)):
            return rms_norm(hidden,gain).astype(np.float16)
        arr=np.asarray(hidden,dtype=np.float32)
        if arr.ndim==1:
            return self.ln_device.apply(0,arr,gain,name).astype(np.float16)
        if arr.ndim!=2 or arr.shape[-1]!=2048:
            raise ValueError('NPU LN expects (tokens,2048) or (2048,)')
        return np.stack([self.ln_device.apply(0,np.ascontiguousarray(row),gain,name).astype(np.float16)
                        for row in arr])

    def reset(self):
        for mixer in self.mixers.values():mixer.reset()
        self.position=0;self.last_routes={}
        self.ticket_generation+=1;self.tickets.clear()

    def expert(self,hidden,prefix):
        if self.fused_experts:return self.linear.expert_fused(hidden,prefix)
        gate,up=self.linear.group('qwen36_moe_gate_up',hidden,
                                  [(prefix+'.gate_proj',2048,512),(prefix+'.up_proj',2048,512)])
        return self.linear(prefix+'.down_proj',silu(gate)*up,512,2048)

    def layer(self,hidden,layer):
        p=f'block{layer:02d}'
        normalized=self._ln(hidden,p+'.input_layernorm',layer)
        if self.assets.config['layer_types'][layer]=='linear_attention':
            qkv,z,a,b=self.linear.group('qwen36_gdn_projection',normalized,
                [(p+'.linear_attn.in_proj_qkv',2048,8192),(p+'.linear_attn.in_proj_z',2048,4096),
                 (p+'.linear_attn.in_proj_a',2048,32),(p+'.linear_attn.in_proj_b',2048,32)])
            tick=time.perf_counter()
            if self.gdn_backend=='c1-fused':
                attention=self.mixers[layer].step_attention(qkv,z,a,b)
                self.stats['mixed_gdn_s']=self.stats.get('mixed_gdn_s',0.)+time.perf_counter()-tick
            else:
                context=self.mixers[layer].step(qkv,z,a,b)
                elapsed=time.perf_counter()-tick
                key='gdn_device_s' if self.gdn_backend in ('c-full','c-hybrid','c-full-stage','c-hybrid-stage','c-k-narrow','c-k-multihead','c1') else 'cpu_math_s'
                self.stats[key]=self.stats.get(key,0.)+elapsed
                attention=self.linear(p+'.linear_attn.out_proj',context,4096,2048)
        else:
            q,k,v=self.linear.group('qwen36_full_attention_projection',normalized,
                [(p+'.self_attn.q_proj',2048,8192),(p+'.self_attn.k_proj',2048,512),(p+'.self_attn.v_proj',2048,512)])
            tick=time.perf_counter();context=self.mixers[layer].step(q,k,v)
            self.stats['cpu_math_s']+=time.perf_counter()-tick
            attention=(context if self.fa_resident_chain is not None else
                       self.linear(p+'.self_attn.o_proj',context,4096,2048))
        hidden=(hidden+attention).astype(np.float16).astype(np.float32)
        normalized=self._ln(hidden,p+'.post_attention_layernorm',layer)
        moe_started=time.perf_counter()
        logits=self.linear(p+'.mlp.gate',normalized,2048,256)
        ids,weights=top8(logits);self.last_routes[layer]=(ids.tolist(),weights.tolist())
        self.linear.begin_experts(layer,ids)
        routed=np.zeros(2048,dtype=np.float32)
        if self.moe_backend in ('batch','device'):
            prefixes=[p+f'.mlp.experts.{expert}' for expert in ids]+[p+'.mlp.shared_expert']
            if self.moe_backend=='device':
                routed,shared=self.linear.expert_device_sum(normalized,prefixes,weights)
            else:
                outputs=self.linear.expert_batch(normalized,prefixes,common_input=True)
                for rank,weight in enumerate(weights):routed+=outputs[rank]*weight
                shared=outputs[-1]
        else:
            for expert,weight in zip(ids,weights):routed+=self.expert(normalized,p+f'.mlp.experts.{expert}')*weight
            shared=self.expert(normalized,p+'.mlp.shared_expert')
        scalar=self.assets.dequant(p+'.mlp.shared_expert_gate',2048,1)[0]@normalized.astype(np.float32)
        output=(self.merge.apply(hidden,routed,shared,scalar) if self.merge is not None else
                (hidden+routed+shared*sigmoid(scalar)).astype(np.float16).astype(np.float32))
        self.stats['moe_total_s']=self.stats.get('moe_total_s',0.)+time.perf_counter()-moe_started
        return output

    def prefill(self,tokens,return_all=False):
        """Layer-major prefill; each union routed expert loads once per layer.

        GDN/KV updates remain chronological within each layer. Expert execution
        may be regrouped, but the final per-token sum preserves original top8 rank.
        """
        if self.moe_backend in ('batch','device') and not 1<=len(tokens)<=128:
            raise ValueError('Batch MoE prefill chunk must contain1..128 tokens')
        if self.moe_backend=='device':
            # Each token uses the same weighted-down/device-sum arithmetic as
            # decode; no silent exact-batch prefill followed by approximate decode.
            rows=[]
            for token in tokens:
                self.linear.cache.position=self.position
                hidden=self.step_hidden(token);rows.append(hidden)
            return np.stack(rows) if return_all else hidden
        hidden=np.stack([self.assets.embedding(t).astype(np.float16).astype(np.float32) for t in tokens])
        for layer in self.layers:
            self._ticket('prefill_layer',layer,self.position,len(tokens))
            p=f'block{layer:02d}';attention=[]
            for row in hidden:
                x=self._ln(row,p+'.input_layernorm',layer)
                if self.assets.config['layer_types'][layer]=='linear_attention':
                    qkv,z,a,b=self.linear.group('qwen36_gdn_projection',x,
                        [(p+'.linear_attn.in_proj_qkv',2048,8192),(p+'.linear_attn.in_proj_z',2048,4096),
                         (p+'.linear_attn.in_proj_a',2048,32),(p+'.linear_attn.in_proj_b',2048,32)])
                    tick=time.perf_counter()
                    if self.gdn_backend=='c1-fused':
                        attention.append(self.mixers[layer].step_attention(qkv,z,a,b))
                        self.stats['mixed_gdn_s']=self.stats.get('mixed_gdn_s',0.)+time.perf_counter()-tick
                    else:
                        context=self.mixers[layer].step(qkv,z,a,b)
                        elapsed=time.perf_counter()-tick
                        key='gdn_device_s' if self.gdn_backend in ('c-full','c-hybrid','c-full-stage','c-hybrid-stage','c-k-narrow','c-k-multihead','c1') else 'cpu_math_s'
                        self.stats[key]=self.stats.get(key,0.)+elapsed
                        attention.append(self.linear(p+'.linear_attn.out_proj',context,4096,2048))
                else:
                    q,k,v=self.linear.group('qwen36_full_attention_projection',x,
                        [(p+'.self_attn.q_proj',2048,8192),(p+'.self_attn.k_proj',2048,512),(p+'.self_attn.v_proj',2048,512)])
                    tick=time.perf_counter();context=self.mixers[layer].step(q,k,v)
                    self.stats['cpu_math_s']+=time.perf_counter()-tick
                    attention.append(context if self.fa_resident_chain is not None else
                                     self.linear(p+'.self_attn.o_proj',context,4096,2048))
            residual=(hidden+np.stack(attention)).astype(np.float16).astype(np.float32)
            normalized=self._ln(residual,p+'.post_attention_layernorm',layer)
            moe_started=time.perf_counter()
            ids=[];weights=[]
            for row in normalized:
                route,w=top8(self.linear(p+'.mlp.gate',row,2048,256));ids.append(route);weights.append(w)
            ids=np.stack(ids);weights=np.stack(weights)
            contributions=np.empty((len(tokens),8,2048),dtype=np.float32)
            def execute(expert,address):
                self.linear.bind_expert(layer,expert,address)
                locations=np.argwhere(ids==expert)
                if self.moe_backend=='batch':
                    values=self.linear.expert_batch(normalized[locations[:,0]],
                        [p+f'.mlp.experts.{expert}']*len(locations))
                    for (token,rank),value in zip(locations,values):contributions[token,rank]=value
                else:
                    for token,rank in locations:
                        contributions[token,rank]=self.expert(normalized[token],p+f'.mlp.experts.{expert}')
            if self.moe_prefill_groups:
                def execute_many(records):
                    tasks=[(int(token),int(rank),expert) for expert,address in records
                           for token,rank in np.argwhere(ids==expert)]
                    for first in range(0,len(tasks),128):
                        chunk=tasks[first:first+128]
                        values=self.linear.expert_batch(normalized[[token for token,rank,e in chunk]],
                            [p+f'.mlp.experts.{e}' for token,rank,e in chunk])
                        for (token,rank,e),value in zip(chunk,values):contributions[token,rank]=value
                self.linear.prefill_expert_groups(layer,ids,execute_many)
            else:self.linear.prefill_experts(layer,ids,execute)
            routed=np.zeros_like(residual)
            for rank in range(8):routed+=contributions[:,rank]*weights[:,rank,None]
            shared=(self.linear.expert_batch(normalized,[p+'.mlp.shared_expert']*len(tokens))
                    if self.moe_backend=='batch' else
                    np.stack([self.expert(row,p+'.mlp.shared_expert') for row in normalized]))
            scalar_weight=self.assets.dequant(p+'.mlp.shared_expert_gate',2048,1)[0]
            # Keep the same per-token GEMV reduction as decode; a batched GEMM
            # changes rounding and can amplify through later routed layers.
            scalar=np.array([scalar_weight@row.astype(np.float32) for row in normalized])
            hidden=(np.stack([self.merge.apply(residual[t],routed[t],shared[t],scalar[t])
                              for t in range(len(tokens))]) if self.merge is not None else
                    (residual+routed+shared*sigmoid(scalar)[:,None]).astype(np.float16).astype(np.float32))
            self.last_routes[layer]=(ids[-1].tolist(),weights[-1].tolist())
            self.stats['moe_total_s']=self.stats.get('moe_total_s',0.)+time.perf_counter()-moe_started
        self.position+=len(tokens);self.stats['tokens']+=len(tokens)
        return hidden if return_all else hidden[-1]

    def step_hidden(self,token,callback=None):
        hidden=self.assets.embedding(token).astype(np.float16).astype(np.float32)
        for layer in self.layers:
            hidden=self.layer(hidden,layer)
            self._ticket('decode',layer,self.position,1)
            if callback:callback(layer,hidden,self.last_routes[layer])
        self.position+=1;self.stats['tokens']+=1
        return hidden

    def normalized_hidden(self,hidden):
        return self._ln(hidden,'model.norm').astype(np.float32)

    def lm_token(self,hidden,read_logits=False):
        normalized=self._ln(hidden,'model.norm')
        if hasattr(self.linear,'argmax'):return self.linear.argmax(normalized,read_logits)
        logits=self.lm_head(hidden);return int(np.argmax(logits)),logits

    def lm_head(self,hidden):
        normalized=self._ln(hidden,'model.norm')
        size=self.assets.config['vocab_size'];logits=np.empty(size,dtype=np.float32)
        for start in range(0,size,1024):
            rows=min(1024,size-start)
            logits[start:start+rows]=self.linear('lm_head',normalized,2048,size,start,rows)
        return logits
