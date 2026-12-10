# Created by hanjunyi
"""NPU residual/gate merge for the MoE output (audit item 5).

Generated q36_moe_merge graph computes hidden + routed + shared*sigmoid(scalar)
using the existing 16-segment ACT table. Host only broadcasts the scalar and
binds addresses; no CPU sigmoid/mul/add on this boundary when enabled.
"""
import ctypes as C
import hashlib
import json
from pathlib import Path
import numpy as np
from runtime.c_activations import table
from runtime.cpp_math import PTR

ROOT = Path(__file__).resolve().parents[1]
MOE_MERGE_LUT = 0x0ff90000


def verify_moe_merge_manifest():
    path = ROOT / 'generated_moe_merge/manifest_moe_merge.json'
    if not path.exists():
        raise FileNotFoundError('generated_moe_merge missing; export Compiler output_moe_merge first')
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != 'q36-moe-merge-v1':
        raise ValueError('Unsupported MoE merge manifest')
    graph = manifest['graph']
    header = ROOT / 'generated_moe_merge' / graph['header']
    if hashlib.sha256(header.read_bytes()).hexdigest() != graph['sha256']:
        raise ValueError('MoE merge header fingerprint mismatch')
    return manifest


class MoeMerge:
    def __init__(self, board):
        verify_moe_merge_manifest()
        self.board = board
        lib = board.lib
        lib.q36_moe_merge_io.argtypes = [C.c_void_p, C.c_void_p] + [PTR] * 5
        lib.q36_moe_merge_io.restype = C.c_int
        board._dma(0, MOE_MERGE_LUT, data=table('sigmoid'))
        self.calls = 0

    def apply(self, hidden, routed, shared, scalar):
        h = np.ascontiguousarray(hidden, dtype=np.float32).reshape(2048)
        r = np.ascontiguousarray(routed, dtype=np.float32).reshape(2048)
        s = np.ascontiguousarray(shared, dtype=np.float32).reshape(2048)
        g = np.full(2048, float(scalar), dtype=np.float32)
        out = np.empty(2048, dtype=np.float32)
        self.board._record_native(lambda: self.board.lib.q36_moe_merge_io(
            self.board.handle, self.board.io_handle,
            h.ctypes.data_as(PTR), r.ctypes.data_as(PTR), s.ctypes.data_as(PTR),
            g.ctypes.data_as(PTR), out.ctypes.data_as(PTR)))
        if not np.isfinite(out).all():
            self.board.poisoned = True
            raise ValueError('Nonfinite NPU MoE merge output')
        self.calls += 1
        return out
