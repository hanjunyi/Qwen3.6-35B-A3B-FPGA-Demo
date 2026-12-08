# Created by hanjunyi
"""Stage-batched C variants. Same math, host boundaries and persistent layout.

No fast handshake or CPUstatefallback; exact comparison to existing C is required.
"""
import ctypes as C
import hashlib
import json
from pathlib import Path
import numpy as np
from runtime.cpp_math import PTR
from runtime.c_state import DeviceGDN
from runtime.c_full import FullDeviceGDN

ROOT=Path(__file__).resolve().parents[1]


def enable_stages(instance):
    manifest=json.loads((ROOT/'generated_gdn_fast/manifest_gdn_fast.json').read_text())
    if manifest['schema']!='q36-gdn-stage-batch-v1':raise ValueError('Unsupported staged GDN manifest')
    for graph in manifest['graphs']:
        path=ROOT/'generated_gdn_fast'/graph['header']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=graph['sha256']:
            raise ValueError('Staged GDN header fingerprint mismatch')
    fn=instance.board.lib.q36_gf_recurrent
    fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,PTR,PTR,PTR,PTR,PTR,PTR]
    fn.restype=C.c_int
    instance.recurrent=fn


class StageHybridGDN(DeviceGDN):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        try:enable_stages(self)
        except BaseException:self.close();raise


class StageFullGDN(FullDeviceGDN):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        try:
            enable_stages(self)
            fn=self.board.lib.q36_gf_conv_silu_io
            fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,PTR,C.POINTER(C.c_uint64),PTR]
            fn.restype=C.c_int
        except BaseException:self.close();raise

    def conv_silu(self,raw):
        output=np.empty(8192,dtype=np.float32)
        params=(C.c_uint64*5)(*self.taps,self.const['silu'])
        self.board._record_native(lambda:self.board.lib.q36_gf_conv_silu_io(self.board.handle,self.board.io_handle,
            self.layer,self.ring,raw.ctypes.data_as(PTR),params,output.ctypes.data_as(PTR)))
        if not np.isfinite(output).all():
            self.board.poisoned=True
            raise ValueError('Nonfinite fused convolution/SiLU output')
        return output
