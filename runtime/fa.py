# Created by hanjunyi
"""NPU full-attention mixer for the Qwen3.6 Demo.

Generated q36_fa_full graph owns rope/KV cache/QK/softmax/AV/gate; the host
only does per-head RMSNorm on 256-dim heads, splits into two 128-dim subheads,
uploads the analytic partial-RoPE64 pew table and the sigmoid LUT, then
concatenates the two 2048-context halves back to 4096 for o_proj.
"""
import ctypes as C
import hashlib
import json
from pathlib import Path
import numpy as np
from runtime.cpp_math import PTR
from runtime.cpu_math import rms_norm, partial_rope
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float32)))

ROOT = Path(__file__).resolve().parents[1]
FA_PEW, FA_SIGMOID = 0x0fe00000, 0x0fe10000
PEW_BYTES_PER_PORT = 65536


def verify_fa_manifest():
    path = ROOT / 'generated_fa/manifest_fa.json'
    if not path.exists():
        raise FileNotFoundError('generated_fa missing; export Compiler output_fa first')
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != 'q36-fa-v2':
        raise ValueError('Unsupported full-attention manifest')
    graph = manifest['graph']
    header = ROOT / 'generated_fa' / graph['header']
    if hashlib.sha256(header.read_bytes()).hexdigest() != graph['sha256']:
        raise ValueError('Full-attention header fingerprint mismatch')
    return manifest


class DeviceFullAttention:
    def __init__(self, provider, layer, q_norm, k_norm, max_tokens=2048,
                 ln_cpu_layers=-1, ln_device=None):
        self.provider, self.layer = provider, layer
        self.board = provider.board
        verify_fa_manifest()
        self.q_norm = np.asarray(q_norm, dtype=np.float32).reshape(256)
        self.k_norm = np.asarray(k_norm, dtype=np.float32).reshape(256)
        self.max_tokens = max_tokens
        self.ln_cpu_layers = ln_cpu_layers
        self.ln_device = ln_device
        lib = self.board.lib
        lib.q36_fa_io.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int] + [PTR] * 8
        lib.q36_fa_io.restype = C.c_int
        self.position = 0

    def reset(self):
        self.position = 0

    def step(self, q_gate, k, v):
        qg = np.asarray(q_gate, dtype=np.float32).reshape(16, 512)
        # Q/K per-head RMSNorm stays on the CPU precision path: the OHBM0807
        # norm lowering assumes MAX_CH_per_HEAD=128 while Qwen3.6 heads are
        # 256-wide, so the generated head-LN graph cannot complete (R129).
        qn = rms_norm(qg[:, :256], self.q_norm)
        kn = rms_norm(np.asarray(k, dtype=np.float32).reshape(2, 256), self.k_norm)
        q = partial_rope(qn[None, :, :], self.position)[0]
        gate = qg[:, 256:]
        kk = partial_rope(kn[None, :, :], self.position)[0]
        vv = np.asarray(v, dtype=np.float32).reshape(2, 256)
        q0 = np.ascontiguousarray(q[:, :128]).ravel()
        q1 = np.ascontiguousarray(q[:, 128:]).ravel()
        k0 = np.ascontiguousarray(kk[:, :128]).ravel()
        k1 = np.ascontiguousarray(kk[:, 128:]).ravel()
        v0 = np.ascontiguousarray(vv[:, :128]).ravel()
        v1 = np.ascontiguousarray(vv[:, 128:]).ravel()
        out0 = np.empty(2048, dtype=np.float32)
        out1 = np.empty(2048, dtype=np.float32)
        self.board._record_native(lambda: self.board.lib.q36_fa_io(
            self.board.handle, self.board.io_handle, self.layer, 1, self.position,
            q0.ctypes.data_as(PTR), q1.ctypes.data_as(PTR), k0.ctypes.data_as(PTR),
            k1.ctypes.data_as(PTR), v0.ctypes.data_as(PTR), v1.ctypes.data_as(PTR),
            out0.ctypes.data_as(PTR), out1.ctypes.data_as(PTR)))
        if not (np.isfinite(out0).all() and np.isfinite(out1).all()):
            self.board.poisoned = True
            raise ValueError('Nonfinite NPU full-attention output')
        # sigmoid output gate on host, matching QWEN3_LN_CPU_LAYERS-style
        # precision workaround for the NPU ACT/LN head-layout limitation.
        gated0 = out0.reshape(16, 128) * sigmoid(gate[:, :128])
        gated1 = out1.reshape(16, 128) * sigmoid(gate[:, 128:])
        context = np.concatenate((gated0, gated1), axis=1).ravel()
        self.position += 1
        return context

    def close(self):
        pass
