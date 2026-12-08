# Created by hanjunyi
"""Optional native CPU FP32 GDN. NumPy reference stays available."""
import ctypes as C
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PTR=C.POINTER(C.c_float)


def fp32(x):return np.ascontiguousarray(x,dtype=np.float32)


class NativeGDN:
    def __init__(self,conv,a_log,dt_bias,norm,eps=1e-6):
        self.lib=C.CDLL(str(ROOT/'build/cpu_kernels.so'))
        self.lib.q36_cpu_gdn_create.argtypes=[PTR,PTR,PTR,PTR,C.c_float]
        self.lib.q36_cpu_gdn_create.restype=C.c_void_p
        self.lib.q36_cpu_gdn_destroy.argtypes=[C.c_void_p]
        self.lib.q36_cpu_gdn_reset.argtypes=[C.c_void_p]
        self.lib.q36_cpu_gdn_state.argtypes=[C.c_void_p,PTR]
        self.lib.q36_cpu_gdn_step.argtypes=[C.c_void_p,PTR,PTR,PTR,PTR,PTR]
        self.lib.q36_cpu_gdn_step.restype=C.c_int
        self.lib.q36_cpu_gdn_core.argtypes=[C.c_void_p,PTR,PTR,PTR,PTR]
        self.lib.q36_cpu_gdn_core.restype=C.c_int
        self.lib.q36_cpu_error.restype=C.c_char_p
        arrays=[fp32(conv).reshape(8192,4),fp32(a_log).reshape(32),fp32(dt_bias).reshape(32),fp32(norm).reshape(128)]
        self.handle=self.lib.q36_cpu_gdn_create(*(x.ctypes.data_as(PTR) for x in arrays),eps)
        if not self.handle:raise RuntimeError(self.lib.q36_cpu_error().decode())
        self.position=0

    def close(self):
        if self.handle:self.lib.q36_cpu_gdn_destroy(self.handle);self.handle=None

    def __del__(self):
        if getattr(self,'handle',None):self.close()

    def reset(self):
        self.lib.q36_cpu_gdn_reset(self.handle);self.position=0

    @property
    def state(self):
        state=np.empty((32,128,128),dtype=np.float32)
        self.lib.q36_cpu_gdn_state(self.handle,state.ctypes.data_as(PTR));return state

    def snapshot(self):
        self.lib.q36_cpu_gdn_snapshot.argtypes=[C.c_void_p,PTR]
        data=np.empty(32*128*128+3*8192,np.float32)
        if self.lib.q36_cpu_gdn_snapshot(self.handle,data.ctypes.data_as(PTR)):
            raise RuntimeError('Native GDN snapshot failed')
        return data,self.position

    def restore(self,snapshot):
        data,position=snapshot
        self.lib.q36_cpu_gdn_restore.argtypes=[C.c_void_p,PTR,C.c_uint64]
        if self.lib.q36_cpu_gdn_restore(self.handle,data.ctypes.data_as(PTR),position):
            raise RuntimeError('Native GDN restore failed')
        self.position=position

    def core(self,raw,a,b):
        args=[fp32(raw).reshape(8192),fp32(a).reshape(32),fp32(b).reshape(32)]
        out=np.empty(4096,dtype=np.float32)
        rc=self.lib.q36_cpu_gdn_core(self.handle,*(x.ctypes.data_as(PTR) for x in args),out.ctypes.data_as(PTR))
        if rc:raise RuntimeError(self.lib.q36_cpu_error().decode())
        self.position+=1;return out

    def step(self,raw,z,a,b):
        args=[fp32(raw).reshape(8192),fp32(z).reshape(4096),fp32(a).reshape(32),fp32(b).reshape(32)]
        out=np.empty(4096,dtype=np.float32)
        rc=self.lib.q36_cpu_gdn_step(self.handle,*(x.ctypes.data_as(PTR) for x in args),out.ctypes.data_as(PTR))
        if rc:raise RuntimeError(self.lib.q36_cpu_error().decode())
        self.position+=1;return out
