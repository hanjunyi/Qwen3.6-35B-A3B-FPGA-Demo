# Created by hanjunyi
"""Complete recurrent-state hybrid: NPUconv/state, explicit exact CPU nonlinearities.

This does NOT claim all GDN maths onNPU. Failing LUT/norm paths remain explicit.
No per-head host DMA; native dispatch batches controls/readback for32heads.
"""
import ctypes as C
import hashlib
import json
from pathlib import Path
import numpy as np
from runtime.cpp_math import fp32,PTR
from runtime.cpu_math import silu,sigmoid,rms_norm
from runtime.layout import pack_feature
from runtime.c_validation import require_fp16_range, recurrent_inputs

ROOT=Path(__file__).resolve().parents[1]


def verify_device_c_manifest():
    path=ROOT/'generated_c/manifest_c.json'
    manifest=json.loads(path.read_text())
    if manifest.get('schema')!='q36-c-hybrid-v1':raise ValueError('Unsupported C graph manifest')
    for graph in manifest['graphs']:
        source=ROOT/'generated_c'/(graph['name']+'.h')
        if 'sha256' in graph and hashlib.sha256(source.read_bytes()).hexdigest()!=graph['sha256']:
            raise ValueError('C generated header fingerprint mismatch: '+source.name)
        symbols=[i['symbol'] for i in graph['inputs']]
        if len(symbols)!=len(set(symbols)) or set(symbols).intersection(o['symbol'] for o in graph['outputs']):
            raise ValueError('C graph external boundary alias: '+graph['name'])
    return manifest


class DeviceGDN:
    def __init__(self,provider,layer,conv,a_log,dt,norm):
        if not 0<=layer<40:raise ValueError('Invalid GDN layer')
        if not provider.board.native_io:raise ValueError('C device GDN requires native I/O')
        self.manifest=verify_device_c_manifest()
        self.provider=provider;self.board=provider.board;self.layer=layer
        if getattr(self.board,'_c_layer_owners',None) is None:self.board._c_layer_owners={}
        if layer in self.board._c_layer_owners:
            raise RuntimeError('C state for this layer is already owned by a live decoder; close it before reuse')
        self._closed=False;self._failed=False
        self.conv=fp32(conv).reshape(8192,4);self.rate=np.exp(fp32(a_log).reshape(32))
        self.dt=fp32(dt).reshape(32);self.norm=fp32(norm).reshape(128)
        self.position=0;self.bank=0;self.ring=0
        b=self.board.lib
        b.q36_c_reset.argtypes=[C.c_void_p,C.c_void_p,C.c_int];b.q36_c_reset.restype=C.c_int
        b.q36_c_conv.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,PTR,C.POINTER(C.c_uint64),PTR];b.q36_c_conv.restype=C.c_int
        b.q36_c_recurrent.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,PTR,PTR,PTR,PTR,PTR,PTR];b.q36_c_recurrent.restype=C.c_int
        self.recurrent=b.q36_c_recurrent
        b.q36_c_read_state.argtypes=[C.c_void_p,C.c_int,C.c_int,PTR];b.q36_c_read_state.restype=C.c_int
        self.taps=[0x0da00000+layer*4096+i*512 for i in range(4)]
        for i,address in enumerate(self.taps):self.board.upload(pack_feature(self.conv[:,i]),address)
        self.reset()
        self._owner_token=object()
        self.board._c_layer_owners[layer]=self._owner_token
    def close(self):
        if getattr(self,'_closed',True):return
        owners=getattr(self.board,'_c_layer_owners',{})
        if owners.get(self.layer) is getattr(self,'_owner_token',None):owners.pop(self.layer,None)
        self._closed=True
    def __del__(self):
        if hasattr(self,'board'):self.close()
    def _check_session(self):
        if self._closed or self._failed or getattr(self.board,'poisoned',False):
            raise RuntimeError('C GDN session is closed or failed')
    def reset(self):
        self._check_session()
        self.board._record_native(lambda:self.board.lib.q36_c_reset(self.board.handle,self.board.io_handle,self.layer))
        self.position=0;self.bank=0;self.ring=0
    @property
    def state(self):
        self._check_session()
        out=np.empty((32,128,128),dtype=np.float32)
        self.board._record_native(lambda:self.board.lib.q36_c_read_state(self.board.io_handle,self.layer,self.bank,out.ctypes.data_as(PTR)))
        return out
    def step(self,raw,z,a,b):
        self._check_session()
        try:return self._step(raw,z,a,b)
        except BaseException:
            self._failed=True
            raise
    def _step(self,raw,z,a,b):
        raw=require_fp16_range(raw,'C hybrid raw QKV').reshape(8192)
        z=require_fp16_range(z,'C hybrid output gate').reshape(4096)
        a=require_fp16_range(a,'C hybrid a').reshape(32);b=require_fp16_range(b,'C hybrid b').reshape(32)
        conv=np.empty(8192,dtype=np.float32)
        self.board._record_native(lambda:self.board.lib.q36_c_conv(self.board.handle,self.board.io_handle,self.layer,self.ring,
            raw.ctypes.data_as(PTR),(C.c_uint64*4)(*self.taps),conv.ctypes.data_as(PTR)))
        mixed=silu(conv);q=mixed[:2048].reshape(16,128);k=mixed[2048:4096].reshape(16,128);v=mixed[4096:].reshape(32,128)
        q=q/np.sqrt(np.sum(q*q,axis=-1,keepdims=True)+1e-6)/np.sqrt(np.float32(128))
        k=k/np.sqrt(np.sum(k*k,axis=-1,keepdims=True)+1e-6)
        q=fp32(np.repeat(q,2,axis=0));k=fp32(np.repeat(k,2,axis=0));v=fp32(v)
        beta=fp32(sigmoid(b)).reshape(32);alpha=fp32(np.exp(-self.rate*np.logaddexp(0,fp32(a).reshape(32)+self.dt)))
        q,k,v,alpha,beta=recurrent_inputs(q,k,v,alpha,beta)
        out=np.empty((32,128),dtype=np.float32)
        self.board._record_native(lambda:self.recurrent(self.board.handle,self.board.io_handle,self.layer,self.bank,
            q.ctypes.data_as(PTR),k.ctypes.data_as(PTR),v.ctypes.data_as(PTR),alpha.ctypes.data_as(PTR),
            beta.ctypes.data_as(PTR),out.ctypes.data_as(PTR)))
        self.bank=1-self.bank;self.ring=(self.ring+1)%3;self.position+=1
        self.board.stats['c_hybrid_calls']=self.board.stats.get('c_hybrid_calls',0)+1
        if not np.isfinite(out).all():self.board.poisoned=True;raise ValueError('Nonfinite deviceGDN output')
        return (rms_norm(out,self.norm,zero_centered=False)*silu(fp32(z).reshape(32,128))).reshape(4096)
