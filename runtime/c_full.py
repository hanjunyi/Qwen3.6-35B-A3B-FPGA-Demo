# Created by hanjunyi
"""Full GDN arithmetic on existing NPU primitives; host only formats data.

Approximate ACT tables/FP16 state; not an accepted accuracy/performance backend.
Host constructs broadcast/padding/head mapping and constant epsilon channels.
No CPU state update or CPU nonlinear correction, no silent fallback to A.
"""
import ctypes as C
import numpy as np
from runtime.c_state import DeviceGDN
from runtime.cpp_math import PTR,fp32
from runtime.c_activations import table,norm_ports
from runtime.c_validation import require_fp16_range, scaled_norm_rows, recurrent_inputs


class FullDeviceGDN(DeviceGDN):
    def __init__(self,provider,layer,conv,a_log,dt,norm):
        super().__init__(provider,layer,conv,a_log,dt,norm)
        # Nonlinear parameterregion is outside resident/cache/state/scratch.
        base=0x0dc00000+layer*4096
        self.const={name:base+offset for name,offset in [('l2',0),('norm',128),('dt',256),('rate',288),
                                                       ('silu',384),('sigmoid',512),('softplus',640),('exp',768)]}
        self.board.upload(norm_ports(np.full(128,1/np.sqrt(128),dtype=np.float32)),self.const['l2'])
        self.board.upload(norm_ports(norm),self.const['norm'])
        from runtime.layout import pack_feature
        self.board.upload(pack_feature(dt),self.const['dt']);self.board.upload(pack_feature(-self.rate),self.const['rate'])
        for name in ['silu','sigmoid','softplus','exp']:self.board._dma(0,self.const[name],data=table(name))
        self.board.lib.q36_c_numeric.argtypes=[C.c_void_p,C.c_void_p,C.c_int,PTR,PTR,C.POINTER(C.c_uint64),PTR]
        self.board.lib.q36_c_numeric.restype=C.c_int

    def numeric(self,kind,first,second,params,count):
        first=require_fp16_range(first,'C numeric input')
        second=None if second is None else require_fp16_range(second,'C numeric second input')
        output=np.empty(count,dtype=np.float32)
        self.board._record_native(lambda:self.board.lib.q36_c_numeric(self.board.handle,self.board.io_handle,kind,
            first.ctypes.data_as(PTR),None if second is None else second.ctypes.data_as(PTR),
            (C.c_uint64*len(params))(*params),output.ctypes.data_as(PTR)))
        if not np.isfinite(output).all():self.board.poisoned=True;raise ValueError('Nonfinite full C numeric output')
        return output

    def conv_silu(self,raw):
        conv=np.empty(8192,dtype=np.float32)
        self.board._record_native(lambda:self.board.lib.q36_c_conv(self.board.handle,self.board.io_handle,self.layer,self.ring,
            raw.ctypes.data_as(PTR),(C.c_uint64*4)(*self.taps),conv.ctypes.data_as(PTR)))
        return self.numeric(0,conv,None,[self.const['silu']],8192)

    def _step(self,raw,z,a,b):
        raw=require_fp16_range(raw,'C raw QKV').reshape(8192)
        z=require_fp16_range(z,'C output gate').reshape(4096)
        a=require_fp16_range(a,'C gate a').reshape(32);b=require_fp16_range(b,'C gate b').reshape(32)
        mixed=self.conv_silu(raw)
        qk_values=np.concatenate((mixed[:2048].reshape(16,128),mixed[2048:4096].reshape(16,128)))
        # Epsilon contribution and exact binary row-range adjustment are format
        # preparation. All sum/rsqrt/gain arithmetic executes on the NPU.
        qk=scaled_norm_rows(qk_values,.001)
        qk=self.numeric(1,qk,None,[self.const['l2']],4096).reshape(32,128)
        query=fp32(np.repeat(qk[:16],2,axis=0)/np.sqrt(np.float32(128)))
        key=fp32(np.repeat(qk[16:],2,axis=0));value=fp32(mixed[4096:].reshape(32,128))
        gates=self.numeric(2,a,b,[self.const[n] for n in ['dt','softplus','rate','exp','sigmoid']],64)
        alpha=fp32(gates[:32]);beta=fp32(gates[32:]);y=np.empty((32,128),dtype=np.float32)
        query,key,value,alpha,beta=recurrent_inputs(query,key,value,alpha,beta)
        self.board._record_native(lambda:self.recurrent(self.board.handle,self.board.io_handle,self.layer,self.bank,
            query.ctypes.data_as(PTR),key.ctypes.data_as(PTR),value.ctypes.data_as(PTR),alpha.ctypes.data_as(PTR),
            beta.ctypes.data_as(PTR),y.ctypes.data_as(PTR)))
        self.bank=1-self.bank;self.ring=(self.ring+1)%3;self.position+=1
        yp=scaled_norm_rows(y,float(np.sqrt(128*1e-6)))
        zp=np.zeros((32,512),dtype=np.float32);zp[:,:128]=z.reshape(32,128)
        output=self.numeric(3,yp,zp,[self.const['norm'],self.const['silu']],4096)
        self.board.stats['c_full_calls']=self.board.stats.get('c_full_calls',0)+1
        return output
