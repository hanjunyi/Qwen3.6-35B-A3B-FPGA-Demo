# Created by hanjunyi
"""Python driver for the 30b-style resident full-attention chain.

Generated headers own q36_fa_full (10 CSR steps) + q36_fa_gate (3 steps) and
the o_proj MVM step; one native entry uploads six attention inputs + the gate
plane and reads back only the o_proj attention output. Binary input scaling for
o_proj is reproduced with an exact power-of-two FP16 scale plane and BN gain;
sigmoid uses the optimal 16-segment ACT table for greedy output identity.
"""
import ctypes as C
import hashlib
import json
from pathlib import Path
import numpy as np
from runtime.c_activations import table
from runtime.cpp_math import PTR
from runtime.layout import identity_bn

ROOT = Path(__file__).resolve().parents[1]
FA_RES_LUT = 0x0fb20000
FA_RES_SCALE = 0x0fb10000
FA_RES_BN = 0x0fb30000
SCALE_EXP = 8


def verify_fa_gate_manifest():
    path = ROOT / 'generated_fa_gate/manifest_fa_gate.json'
    if not path.exists():
        raise FileNotFoundError('generated_fa_gate missing; export Compiler output_fa_gate first')
    m = json.loads(path.read_text())
    if m.get('schema') != 'q36-fa-gate-v1' or m.get('steps') != 3:
        raise ValueError('Unsupported FA gate manifest')
    g = m['graph']
    header = ROOT / 'generated_fa_gate' / g['header']
    if hashlib.sha256(header.read_bytes()).hexdigest() != g['sha256']:
        raise ValueError('FA gate header fingerprint mismatch')
    return m


class FAResident:
    def __init__(self, board):
        verify_fa_gate_manifest()
        self.board = board
        lib = board.lib
        lib.q36_fa_resident_io.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int] + [PTR] * 7 + [C.POINTER(C.c_uint64), PTR]
        lib.q36_fa_resident_io.restype = C.c_int
        board._dma(0, FA_RES_LUT, data=table('sigmoid', 'optimal'))
        half = np.float16(float(2 ** SCALE_EXP)).view(np.uint16).item()
        board.upload(np.full((32, 128), half, dtype=np.uint16).view(np.uint8), FA_RES_SCALE)
        board.upload(identity_bn(2048, 1.0 / float(2 ** SCALE_EXP)).view(np.uint8), FA_RES_BN)
        self.calls = 0

    def apply(self, layer, position, q0, q1, k0, k1, v0, v1, gate, oproj_w):
        params = (C.c_uint64 * 4)(FA_RES_LUT, FA_RES_SCALE, oproj_w, FA_RES_BN)
        attention = np.empty(2048, dtype=np.float32)
        ptr = [np.ascontiguousarray(x, dtype=np.float32).ctypes.data_as(PTR)
               for x in (q0, q1, k0, k1, v0, v1)]
        g = np.ascontiguousarray(gate, dtype=np.float32).ctypes.data_as(PTR)
        self.board._record_native(lambda: self.board.lib.q36_fa_resident_io(
            self.board.handle, self.board.io_handle, layer, 1, position,
            ptr[0], ptr[1], ptr[2], ptr[3], ptr[4], ptr[5], g, params,
            attention.ctypes.data_as(PTR)))
        if not np.isfinite(attention).all():
            self.board.poisoned = True
            raise ValueError('Nonfinite resident attention output')
        self.calls += 1
        return attention
