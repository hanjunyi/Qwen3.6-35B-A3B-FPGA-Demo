# Created by hanjunyi
"""Experimental C1 CPU-state/NPU-output backends; NOT complete scheme C."""
import ctypes as C
import time
import numpy as np
from runtime.cpp_math import NativeGDN
from runtime.layout import pack_feature,unpack_feature
from runtime.cpu_math import rms_norm,silu


def norm_ports(weight):
    gains=np.zeros(512,dtype='<f2');gains[:128]=weight
    return np.ascontiguousarray((gains.view('<u2').astype('<u4')<<16).reshape(2,32,8)
                                .transpose(1,0,2).reshape(32,16))


def silu_table():
    wt=[0x0000,0x94e9,0xa42a,0xaa55,0xadf1,0xa7ce,0x2d4c,0x3375,0x365f,0x38bc,0x3a56,0x3bbf,0x3c5b,0x3c22,0x3c04,0x3c00]
    bias=[0x0000,0xa2a9,0xaf46,0xb459,0xb6c3,0xb517,0xb1e1,0xac88,0x9ffa,0x9ceb,0xad67,0xb387,0xb69e,0xb27d,0xa847,0x0000]
    regions=[0xca00,0xc6ae,0xc4c3,0xc2f3,0xbeb4,0xbcbf,0xba02,0xb61b,0xa3e7,0x365c,0x3ad7,0x3de8,0x438d,0x45b0,0x4900,0x0000]
    out=np.zeros(128,dtype=np.uint8);out[:96]=np.array(wt+bias+regions,dtype='<u2').view(np.uint8)
    return out


class C1GDN(NativeGDN):
    def __init__(self,board,layer,conv,a_log,dt,norm,eps=1e-6,provider=None):
        super().__init__(conv,a_log,dt,norm,eps)
        self.board=board;self.eps=eps;self.norm=np.asarray(norm,dtype=np.float32).reshape(128)
        self.provider=provider;self.layer=layer
        self.norm_addr=0x0d900000+layer*4096;self.lut_addr=0x0d800000
        if board.poisoned:raise RuntimeError('FPGA session failed')
        board.upload(norm_ports(norm),self.norm_addr);board._dma(0,self.lut_addr,data=silu_table())
        for symbol in ['q36_c1_graph','q36_c1_fused_graph']:
            func=getattr(board.lib,symbol)
            func.argtypes=[C.c_void_p,C.POINTER(C.c_uint64),C.POINTER(C.c_uint64),C.c_uint64];func.restype=C.c_int

    def _inputs(self,raw,z,a,b):
        if self.board.poisoned:raise RuntimeError('FPGA session failed')
        y=self.core(raw,a,b).reshape(32,128)
        maximum=float(np.max(np.abs(y)))
        if maximum<1e-12:return y,None
        row_max=np.max(np.abs(y),axis=-1,keepdims=True)
        amp=np.exp2(np.clip(np.floor(np.log2(8./np.maximum(row_max,1e-30))),-8,20))
        var=np.mean(y*y,axis=-1,keepdims=True)
        if np.any((var>0)&(var*amp*amp<.01)):
            # Explicit whole-output fallback handles heterogeneous head scales
            # below the bounded amplification range; never misnormalize a row.
            return y,None
        yp=np.zeros((32,512),dtype=np.float16);zp=np.zeros_like(yp)
        yp[:,:128]=y*amp;zp[:,:128]=np.asarray(z).reshape(32,128)
        correction=np.sqrt(var/np.maximum(var+self.eps,1e-30))
        return y,(yp,zp,correction)

    def step(self,raw,z,a,b):
        y,prepared=self._inputs(raw,z,a,b)
        if prepared is None:
            self.board.stats['c1_cpu_fallbacks']=self.board.stats.get('c1_cpu_fallbacks',0)+1
            return (rms_norm(y,self.norm,self.eps,zero_centered=False)*silu(np.asarray(z).reshape(32,128))).reshape(4096)
        yp,zp,correction=prepared
        self.board.upload(pack_feature(yp),0x0e400000);self.board.upload(pack_feature(zp),0x0e410000)
        self._run('q36_c1_graph',[0x0e400000,0x0e410000],[self.norm_addr,self.lut_addr],0x0e420000)
        out=unpack_feature(self.board.read_ports(0x0e420000,1024,'<f2'),512,32)[:,:128].astype(np.float32)
        out*=correction
        if not np.isfinite(out).all():self.board.poisoned=True;raise ValueError('Nonfinite C1 output')
        return out.reshape(4096)

    def step_attention(self,raw,z,a,b):
        """Fused device gate+outprojection; return2048attention, not4096context."""
        y,prepared=self._inputs(raw,z,a,b)
        prefix=f'block{self.layer:02d}.linear_attn.out_proj'
        if prepared is None:
            context=(rms_norm(y,self.norm,self.eps,zero_centered=False)*silu(np.asarray(z).reshape(32,128))).reshape(4096)
            self.board.stats['c1_cpu_fallbacks']=self.board.stats.get('c1_cpu_fallbacks',0)+1
            return self.provider(prefix,context,4096,2048)
        yp,zp,correction=prepared;cp=np.zeros((32,512),dtype=np.float16);cp[:,:128]=correction
        out=self.board.c1_fused(yp,zp,cp,
            [self.norm_addr,self.lut_addr,self.provider.c1_expanded[prefix],self.provider._bn(2048)])
        if not np.isfinite(out).all():self.board.poisoned=True;raise ValueError('Nonfinite C1 attention')
        return out

    def _run(self,name,inputs,params,address):
        tick=time.perf_counter()
        rc=getattr(self.board.lib,name)(self.board.handle,(C.c_uint64*len(inputs))(*inputs),
              (C.c_uint64*len(params))(*params),address)
        self.board.stats['c1_graph_s']=self.board.stats.get('c1_graph_s',0.)+time.perf_counter()-tick
        self.board.stats['c1_calls']=self.board.stats.get('c1_calls',0)+1
        if rc:self.board.poisoned=True;raise RuntimeError(self.board.lib.q36_error().decode())
