# Created by hanjunyi
"""NPU arithmetic for the three remaining host boundaries of full attention.

Section 3 of GDN_NPU_OFFLOAD_AUDIT: per-head Q/K RMSNorm, analytic partial
RoPE64 and the sigmoid output gate. All three execute in generated
backend.build graphs; Python only does deterministic format preparation
(zero padding, the qwen pair permutation, pew/LUT planes) and address binding.
No CPU fallback for these operators when the offload switch is enabled.
"""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from runtime.c_activations import table
from runtime.cpp_math import PTR
from runtime.ln import pack_ln_weight

ROOT = Path(__file__).resolve().parents[1]
FA_OFF_INPUT = 0x0fe20000
FA_OFF_NORM_OUT = 0x0fe30000
FA_OFF_NORM_W = 0x0fe40000
FA_OFF_NORM_W_STRIDE = 0x1000
FA_OFF_ROPE_OUT = 0x0fe60000
FA_OFF_ROPE_INPUT = 0x0fe70000
FA_OFF_GATE_CTX = 0x0fe80000
FA_OFF_GATE_IN = 0x0fe90000
FA_OFF_GATE_LUT = 0x0fea0000
FA_OFF_GATE_SCRATCH = 0x0feb0000
FA_OFF_GATE_OUT = 0x0fec0000
FA_PEW = 0x0fe00000
PEW_BYTES_PER_PORT = 65536
MAX_TOKEN = 2048
GRAPH_NAMES = ('q36_fa_qnorm', 'q36_fa_knorm', 'q36_fa_rope_q',
               'q36_fa_rope_k', 'q36_fa_gate_mul')


def verify_fa_offload_manifest():
    path = ROOT / 'generated_fa_offload/manifest_fa_offload.json'
    if not path.exists():
        raise FileNotFoundError('generated_fa_offload missing; export Compiler output_fa_offload first')
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != 'q36-fa-offload-v1':
        raise ValueError('Unsupported full-attention offload manifest')
    if [g['name'] for g in manifest['graphs']] != list(GRAPH_NAMES):
        raise ValueError('Unexpected offload graph set')
    heads = manifest['heads']
    for key, value in [('query_heads', 16), ('kv_heads', 2), ('head_dim', 256),
                       ('subhead_dim', 128), ('rotary_dim', 64),
                       ('physical_norm_width', 512), ('logical_channels', 256),
                       ('gate_pack_width', 8192)]:
        if heads.get(key) != value:
            raise ValueError('Head/layout mismatch in offload manifest: ' + key)
    for graph in manifest['graphs']:
        header = ROOT / 'generated_fa_offload' / graph['header']
        if hashlib.sha256(header.read_bytes()).hexdigest() != graph['sha256']:
            raise ValueError('Offload header fingerprint mismatch: ' + header.name)
    bindings = ROOT / 'generated_fa_offload/bindings_fa_offload.h'
    if not bindings.exists():
        raise FileNotFoundError('Offload bindings header missing')
    return manifest


def pack_norm_weight(gain):
    """256-dim zero-centered gain -> 512-wide NPU norm plane (32 ports x 64 B)."""
    g = np.asarray(gain, dtype=np.float32).reshape(256)
    padded = np.zeros(512, dtype=np.float32)
    padded[:256] = g  # pack_ln_weight adds 1.0 (CPU zero-centered weight)
    return pack_ln_weight(padded, 1, 512)


def pew_table(sin_sign=1):
    """Analytic [cos64|sin64] FP16 per position, 8 ports x 65536 bytes.

    This is the same pew plane format as the 30b/8b reference packing; only
    the analytic values are generated locally. sin_sign is a diagnostic switch
    for the hardware qwen rotation convention (verified by tools/probe_fa_rope.py).
    """
    if sin_sign not in (-1, 1):
        raise ValueError('sin_sign must be +/-1')
    freq_index = np.arange(0, 64, 2, dtype=np.float32)
    values = np.empty((MAX_TOKEN, 128), dtype=np.float16)
    for position in range(MAX_TOKEN):
        freq = np.float32(position) / (np.float32(1e7) ** (freq_index / np.float32(64)))
        values[position, :64] = np.tile(np.cos(freq), 2).astype(np.float16)
        values[position, 64:] = (sin_sign * np.tile(np.sin(freq), 2)).astype(np.float16)
    return np.ascontiguousarray(values.reshape(MAX_TOKEN, 8, 16)
                                .transpose(1, 0, 2).copy().view(np.uint8).reshape(8, PEW_BYTES_PER_PORT))


def norm_rows(x, heads):
    """(heads,256) logical heads -> zero-padded (heads*512,) physical norm rows."""
    a = np.asarray(x, dtype=np.float32).reshape(heads, 256)
    out = np.zeros((heads, 512), dtype=np.float32)
    out[:, :256] = a
    return np.ascontiguousarray(out.ravel())


def norm_rows_unpack(x, heads):
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32).reshape(heads, 512)[:, :256])


def rope_pack(x0, heads):
    """(heads,128) first subhead -> qwen pair layout (i,i+64).

    CPU partial_rope64 rotates pairs (i,i+32) within the first 64 dims; the
    hardware rope_qwen rotates pairs (i,i+64) of a 128-dim row. Placing
    [0..31] at [0..31] and [32..63] at [64..95] makes both rotations identical
    for the analytic cos/sin, while dims [64..127] stay unrotated on host.
    """
    a = np.asarray(x0, dtype=np.float32).reshape(heads, 128)
    out = np.zeros((heads, 128), dtype=np.float32)
    out[:, :32] = a[:, :32]
    out[:, 64:96] = a[:, 32:64]
    return np.ascontiguousarray(out.ravel())


def rope_unpack(rotated, original, heads):
    """Inverse permutation; untouched [64..128) dims come from the input."""
    r = np.asarray(rotated, dtype=np.float32).reshape(heads, 128)
    a = np.asarray(original, dtype=np.float32).reshape(heads, 128).copy()
    a[:, :32] = r[:, :32]
    a[:, 32:64] = r[:, 64:96]
    return np.ascontiguousarray(a.ravel())


def gate_rows(x):
    """(16,256) -> 8192-channel NPU ACT layout (16 heads x 512 padded rows)."""
    a = np.asarray(x, dtype=np.float32).reshape(16, 256)
    out = np.zeros((16, 512), dtype=np.float32)
    out[:, :256] = a
    return np.ascontiguousarray(out.ravel())


class FAOffload:
    def __init__(self, board, sin_sign=None):
        verify_fa_offload_manifest()
        self.board = board
        sign = int(os.environ.get('QWEN36_FA_ROPE_SIN_SIGN', '1')) if sin_sign is None else int(sin_sign)
        if sign not in (-1, 1):
            raise ValueError('QWEN36_FA_ROPE_SIN_SIGN must be +/-1')
        self.sin_sign = sign
        lib = board.lib
        lib.q36_fa_offload.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int,
                                       PTR, PTR, C.POINTER(C.c_uint64), PTR]
        lib.q36_fa_offload.restype = C.c_int
        self.weights = {}
        plane = pew_table(sign)
        for port in range(8):
            board._dma(port, FA_PEW, data=plane[port])
        board._dma(0, FA_OFF_GATE_LUT, data=table('sigmoid'))
        self.calls = [0] * 5

    def _run(self, kind, last_token, first, second, params, count):
        data = np.ascontiguousarray(first, dtype=np.float32)
        other = None if second is None else np.ascontiguousarray(second, dtype=np.float32)
        out = np.empty(count, dtype=np.float32)
        addresses = (C.c_uint64 * len(params))(*params)
        self.board._record_native(lambda: self.board.lib.q36_fa_offload(
            self.board.handle, self.board.io_handle, kind, last_token,
            data.ctypes.data_as(PTR),
            None if other is None else other.ctypes.data_as(PTR),
            addresses, out.ctypes.data_as(PTR)))
        if not np.isfinite(out).all():
            self.board.poisoned = True
            raise ValueError('Nonfinite NPU attention offload output')
        self.calls[kind] += 1
        return out

    def _norm_weight(self, gain):
        g = np.ascontiguousarray(gain, dtype=np.float32).reshape(256)
        key = g.tobytes()
        if key not in self.weights:
            self.weights[key] = FA_OFF_NORM_W + len(self.weights) * FA_OFF_NORM_W_STRIDE
            self.board.upload(pack_norm_weight(g), self.weights[key])
        return self.weights[key]

    def qnorm(self, q, gain):
        out = self._run(0, 0, norm_rows(q, 16), None,
                        [FA_OFF_INPUT, self._norm_weight(gain), FA_OFF_NORM_OUT], 8192)
        return norm_rows_unpack(out, 16)

    def knorm(self, k, gain):
        out = self._run(1, 0, norm_rows(k, 2), None,
                        [FA_OFF_INPUT, self._norm_weight(gain), FA_OFF_NORM_OUT], 1024)
        return norm_rows_unpack(out, 2)

    def rope(self, x0, heads, position):
        packed = rope_pack(x0, heads)
        params = [FA_OFF_ROPE_INPUT, FA_PEW, FA_OFF_ROPE_OUT]
        out = self._run(2 if heads == 16 else 3, position, packed, None,
                        params, heads * 128)
        # Dims [64..128) are not rotated: restore them from the original
        # subhead, not from the permuted qwen-pair layout.
        return rope_unpack(out, x0, heads)

    def gate_mul(self, out0, out1, gate):
        context = np.concatenate((np.asarray(out0, dtype=np.float32).reshape(16, 128),
                                  np.asarray(out1, dtype=np.float32).reshape(16, 128)), axis=1)
        out = self._run(4, 0, gate_rows(context), gate_rows(gate),
                        [FA_OFF_GATE_CTX, FA_OFF_GATE_IN, FA_OFF_GATE_LUT,
                         FA_OFF_GATE_SCRATCH, FA_OFF_GATE_OUT], 8192)
        return np.ascontiguousarray(out.reshape(16, 512)[:, :256].ravel())
