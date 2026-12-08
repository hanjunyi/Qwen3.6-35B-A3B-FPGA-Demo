# Created by hanjunyi
"""One real quantized MTP decoder block, shared main embedding/LM head.

MTP cache positions refer to source hidden positions: hidden(x_i) is paired
with embedding(x_{i+1}), at position i (shifted-token vLLM convention).
Returned MTP hidden is normalized; recursive drafts use it unchanged.
"""
import numpy as np
from runtime.cpu_math import FullAttention,rms_norm,silu,sigmoid,top8


class MTPPredictor:
    def __init__(self,assets,linear,max_tokens=2048):
        self.assets=assets;self.linear=linear
        self.attention=FullAttention(assets.norm('mtp.layers.0.self_attn.q_norm',256),
                                     assets.norm('mtp.layers.0.self_attn.k_norm',256),max_tokens=max_tokens)
        self.stats={'steps':0,'draft_steps':0,'sync_steps':0}
        self.failed=False

    @property
    def position(self):return self.attention.position

    def snapshot(self):return self.attention.position

    def restore(self,position):
        if not 0<=position<=self.attention.position:raise ValueError('Invalid MTP KV rollback length')
        self.attention.position=position

    def step(self,source_hidden,next_token,position,draft=False):
        if getattr(self,'failed',False):raise RuntimeError('MTP draft session failed; restart or use --no-mtp')
        try:return self._step(source_hidden,next_token,position,draft)
        except BaseException:
            self.failed=True
            raise

    def _step(self,source_hidden,next_token,position,draft=False):
        if position!=self.position:raise ValueError(f'MTP shifted position mismatch: expected{self.position}, got{position}')
        p='mtp.layers.0'
        embedding=rms_norm(self.assets.embedding(next_token),self.assets.norm('mtp.pre_fc_norm_embedding',2048))
        previous=rms_norm(source_hidden,self.assets.norm('mtp.pre_fc_norm_hidden',2048))
        hidden=self.linear('mtp.fc',np.r_[embedding,previous],4096,2048)
        normalized=rms_norm(hidden,self.assets.norm(p+'.input_layernorm',2048)).astype(np.float16)
        q,k,v=self.linear.group('qwen36_full_attention_projection',normalized,
            [(p+'.self_attn.q_proj',2048,8192),(p+'.self_attn.k_proj',2048,512),(p+'.self_attn.v_proj',2048,512)])
        context=self.attention.step(q,k,v)
        hidden=(hidden+self.linear(p+'.self_attn.o_proj',context,4096,2048)).astype(np.float16).astype(np.float32)
        normalized=rms_norm(hidden,self.assets.norm(p+'.post_attention_layernorm',2048)).astype(np.float16)
        ids,weights=top8(self.linear(p+'.mlp.gate',normalized,2048,256))
        if hasattr(self.linear,'cache'):
            self.linear.cache.phase='mtp_draft' if draft else 'mtp_sync'
            self.linear.cache.position=position
        self.linear.begin_experts(0,ids)
        prefixes=[p+f'.mlp.experts.{e}' for e in ids]+[p+'.mlp.shared_expert']
        if hasattr(self.linear,'expert_batch'):
            outputs=self.linear.expert_batch(normalized,prefixes,common_input=True)
        else:
            outputs=[]
            for prefix in prefixes:
                gate,up=self.linear.group('qwen36_moe_gate_up',normalized,
                    [(prefix+'.gate_proj',2048,512),(prefix+'.up_proj',2048,512)])
                outputs.append(self.linear(prefix+'.down_proj',silu(gate)*up,512,2048))
        routed=np.zeros(2048,np.float32)
        for i,weight in enumerate(weights):routed+=outputs[i]*weight
        scalar=self.assets.dequant(p+'.mlp.shared_expert_gate',2048,1)[0]@normalized.astype(np.float32)
        hidden=(hidden+routed+outputs[-1]*sigmoid(scalar)).astype(np.float16).astype(np.float32)
        self.stats['steps']+=1;self.stats['draft_steps' if draft else 'sync_steps']+=1
        output=rms_norm(hidden,self.assets.norm('mtp.norm',2048)).astype(np.float16).astype(np.float32)
        if not np.isfinite(output).all():raise ValueError('Nonfinite MTP normalized hidden')
        return output

    def token(self,normalized_hidden):
        # MTP already applied mtp.norm: never apply main final norm a second time.
        return self.linear.argmax(normalized_hidden,False)[0]

    def close(self):self.linear.close()
