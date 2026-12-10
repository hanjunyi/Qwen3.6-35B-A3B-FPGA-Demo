# Created by hanjunyi
"""NPU SiLU(gate)*up for the MoE batch boundary (30b ops->act/elem_mul analogue).

The generated graph uses the existing 16-segment ACT table, so this is an
approximation of FP32 SiLU, not a bit-exact replacement; validation uses the
same finite 1% relative-L2 gate as the other experimental MoE paths.
"""
import ctypes as C
import hashlib
import json
from pathlib import Path
import numpy as np
from runtime.c_activations import table
from runtime.cpp_math import PTR

ROOT = Path(__file__).resolve().parents[1]
MOE_ACT_LUT = 0x0e970000


def verify_moe_act_manifest():
    path = ROOT / 'generated_moe_act/manifest_moe_act.json'
    if not path.exists():
        raise FileNotFoundError('generated_moe_act missing; export Compiler output_moe_act first')
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != 'q36-moe-act-v1':
        raise ValueError('Unsupported MoE ACT manifest')
    graph = manifest['graph']
    header = ROOT / 'generated_moe_act' / graph['header']
    if hashlib.sha256(header.read_bytes()).hexdigest() != graph['sha256']:
        raise ValueError('MoE ACT header fingerprint mismatch')
    if manifest['channels'] != 8192 or manifest['items_per_call'] != 16:
        raise ValueError('Unexpected MoE ACT geometry')
    return manifest


class MoeAct:
    def __init__(self, board):
        verify_moe_act_manifest()
        self.board = board
        lib = board.lib
        lib.q36_moe_act_mul_io.argtypes = [C.c_void_p, C.c_void_p, C.c_int, PTR, PTR, PTR]
        lib.q36_moe_act_mul_io.restype = C.c_int
        board._dma(0, MOE_ACT_LUT, data=table('silu'))
        self.calls = 0

    def apply(self, gate, up):
        g = np.ascontiguousarray(gate, dtype=np.float32)
        u = np.ascontiguousarray(up, dtype=np.float32)
        if g.shape != u.shape or g.ndim != 2 or g.shape[1] != 512:
            raise ValueError('MoE ACT expects (items,512) gate/up rows')
        out = np.empty_like(g)
        self.board._record_native(lambda: self.board.lib.q36_moe_act_mul_io(
            self.board.handle, self.board.io_handle, g.shape[0],
            g.ctypes.data_as(PTR), u.ctypes.data_as(PTR), out.ctypes.data_as(PTR)))
        if not np.isfinite(out).all():
            self.board.poisoned = True
            raise ValueError('Nonfinite NPU MoE ACT/MUL output')
        self.calls += 1
        return out
