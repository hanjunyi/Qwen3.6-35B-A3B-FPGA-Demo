# Created by hanjunyi
"""NPU full-attention mixer for the Qwen3.6 Demo.

Generated q36_fa_full graph owns KV cache/QK/softmax/AV. Default host path
keeps per-head RMSNorm, partial-RoPE64 and the sigmoid output gate on CPU
(QWEN3_LN_CPU_LAYERS-style precision boundary). Optional npu_offload routes
those three operators through generated_fa_offload backend.build graphs.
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
                 ln_cpu_layers=-1, ln_device=None, npu_offload=False, offload=None,
                 fa_resident=None):
        self.provider, self.layer = provider, layer
        self.board = provider.board
        verify_fa_manifest()
        self.q_norm = np.asarray(q_norm, dtype=np.float32).reshape(256)
        self.k_norm = np.asarray(k_norm, dtype=np.float32).reshape(256)
        self.max_tokens = max_tokens
        self.ln_cpu_layers = ln_cpu_layers
        self.ln_device = ln_device
        self.npu_offload = bool(npu_offload)
        self.offload = offload
        self.fa_resident = fa_resident
        if fa_resident is not None:
            from runtime.fa_resident import FAResident, verify_fa_gate_manifest
            verify_fa_gate_manifest()
        if self.npu_offload and self.offload is None:
            from runtime.fa_offload import FAOffload, verify_fa_offload_manifest
            verify_fa_offload_manifest()
            self.offload = FAOffload(self.board)
        lib = self.board.lib
        lib.q36_fa_io.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int] + [PTR] * 8
        lib.q36_fa_io.restype = C.c_int
        self.position = 0

    def reset(self):
        self.position = 0

    def step(self, q_gate, k, v):
        qg = np.asarray(q_gate, dtype=np.float32).reshape(16, 512)
        # Default Q/K per-head RMSNorm stays on the CPU precision path (the
        # direct 256-wide head-LN graph cannot complete, R129). npu_offload uses
        # 512-wide padded rows with logical_channels=256 instead.
        if self.npu_offload:
            qn = self.offload.qnorm(qg[:, :256], self.q_norm)
            kn = self.offload.knorm(np.asarray(k, dtype=np.float32).reshape(2, 256), self.k_norm)
            # Only the first 128-dim subhead carries the rotary 64 dims; the
            # qwen pair permutation and pew lookup execute in the NPU graph.
            q0 = self.offload.rope(qn[:, :128], 16, self.position).reshape(16, 128)
            k0 = self.offload.rope(kn[:, :128], 2, self.position).reshape(2, 128)
            q = np.concatenate((q0, qn[:, 128:]), axis=1)
            kk = np.concatenate((k0, kn[:, 128:]), axis=1)
        else:
            qn = rms_norm(qg[:, :256], self.q_norm)
            kn = rms_norm(np.asarray(k, dtype=np.float32).reshape(2, 256), self.k_norm)
            q = partial_rope(qn[None, :, :], self.position)[0]
            kk = partial_rope(kn[None, :, :], self.position)[0]
        gate = qg[:, 256:]
        vv = np.asarray(v, dtype=np.float32).reshape(2, 256)
        q0 = np.ascontiguousarray(q[:, :128]).ravel()
        q1 = np.ascontiguousarray(q[:, 128:]).ravel()
        k0 = np.ascontiguousarray(kk[:, :128]).ravel()
        k1 = np.ascontiguousarray(kk[:, 128:]).ravel()
        v0 = np.ascontiguousarray(vv[:, :128]).ravel()
        v1 = np.ascontiguousarray(vv[:, 128:]).ravel()
        if self.fa_resident is not None:
            attention = self.fa_resident.apply(self.layer, self.position,
                q0, q1, k0, k1, v0, v1, gate,
                self.provider._weight(f'block{self.layer:02d}.self_attn.o_proj', 4096, 2048))
            self.position += 1
            return attention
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
        # Default sigmoid output gate is on host; npu_offload uses the
        # generated 8192-channel ACT + elementwise mul graph.
        if self.npu_offload:
            context = self.offload.gate_mul(out0, out1, gate)
        else:
            gated0 = out0.reshape(16, 128) * sigmoid(gate[:, :128])
            gated1 = out1.reshape(16, 128) * sigmoid(gate[:, 128:])
            context = np.concatenate((gated0, gated1), axis=1).ravel()
        self.position += 1
        return context

    def close(self):
        pass
