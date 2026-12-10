# Created by hanjunyi
"""NPU RMSNorm helper and QWEN3_LN_CPU_LAYERS selection.

Default -1: all LN on NPU. Non-negative N: decoder layers 0..N keep their
LN0/LNQ/LNK/LN1 on CPU (like 30b QWEN3_LN_CPU_LAYERS=0 => one layer on CPU),
other layers and OutLayer LN use the generated NPU graphs.
"""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from runtime.cpp_math import PTR

ROOT = Path(__file__).resolve().parents[1]
LN_WEIGHT_BASE = 0x0fd40000
LN_WEIGHT_STRIDE = 0x1000


def parse_ln_cpu_layers(value=None):
    raw = os.environ.get('QWEN3_LN_CPU_LAYERS', '-1') if value is None else str(value)
    try:
        return int(raw)
    except ValueError:
        raise ValueError('QWEN3_LN_CPU_LAYERS must be an integer; -1 means all LN on NPU')


def cpu_ln_selected(layer, value):
    return value >= 0 and 0 <= layer <= value


def pack_ln_weight(gain, heads, chin):
    """FP16 gain into int32 words (gain<<16|bias0), 256-word groups, 8 words/port/group."""
    g = np.asarray(gain, dtype=np.float32).ravel()
    if g.size == chin and heads > 1:
        g = np.tile(g, heads)  # per-head norm weight is shared across heads
    g = g.reshape(heads, chin)
    # CPU rms_norm uses a zero-centered weight (effective gain 1+w), while the
    # NPU LN graph applies the plane value directly as gain.
    gh = (g + 1.0).astype(np.float16).view(np.uint16).astype(np.uint32)
    per_head = ((chin + 511) // 512) * 512
    words = np.zeros(heads * per_head, dtype=np.uint32)
    for b in range(heads):
        words[b * per_head:b * per_head + chin] = gh[b] << 16
    groups = words.size // 256
    plane = words.reshape(groups, 32, 8).transpose(1, 0, 2).reshape(32, groups * 8)
    return np.ascontiguousarray(plane.view(np.uint8))


def verify_ln_manifest():
    path = ROOT / 'generated_ln/manifest_ln.json'
    if not path.exists():
        raise FileNotFoundError('generated_ln missing; export Compiler output_ln first')
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != 'q36-ln-v1':
        raise ValueError('Unsupported LN manifest')
    for graph in manifest['graphs']:
        header = ROOT / 'generated_ln' / graph['header']
        if hashlib.sha256(header.read_bytes()).hexdigest() != graph['sha256']:
            raise ValueError('LN header fingerprint mismatch: ' + header.name)
    return manifest


class DeviceRMSNorm:
    def __init__(self, board):
        self.board = board
        verify_ln_manifest()
        lib = board.lib
        lib.q36_ln_apply.argtypes = [C.c_void_p, C.c_void_p, C.c_int, PTR, C.c_uint64, PTR]
        lib.q36_ln_apply.restype = C.c_int
        self.weights = {}
        self.calls = 0

    def _weight_addr(self, key, gain, heads, chin):
        if key not in self.weights:
            address = LN_WEIGHT_BASE + len(self.weights) * LN_WEIGHT_STRIDE
            self.board.upload(pack_ln_weight(gain, heads, chin), address)
            self.weights[key] = address
        return self.weights[key]

    def apply(self, kind, x, gain, key, heads=1, chin=2048):
        # Only kind 0 (ordinary [1,1,2048]) is used by the runtime; kinds 1/2
        # are kept for diagnostics but their 256-wide head graphs are not
        # supported by the OHBM0807 norm lowering.
        if kind != 0:
            raise ValueError('Per-head NPU LN is unsupported for 256-wide heads')
        data = np.ascontiguousarray(x, dtype=np.float32)
        out = np.empty(data.size, dtype=np.float32)
        weight = self._weight_addr(key, gain, heads, chin)
        self.board._record_native(lambda: self.board.lib.q36_ln_apply(
            self.board.handle, self.board.io_handle, kind, data.ctypes.data_as(PTR),
            weight, out.ctypes.data_as(PTR)))
        if not np.isfinite(out).all():
            self.board.poisoned = True
            raise ValueError('Nonfinite NPU LN output')
        self.calls += 1
        return out
