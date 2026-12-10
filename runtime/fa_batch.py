# Created by hanjunyi
"""Host-managed cumulative attention with generated-step scheduling (item 4).

Instead of trusting the hardware cache engine across launches, keep all seen
Q/K/V on the host in the 128-dim subhead layout and re-run the generated
q36_fa_full graph as a token batch (token=N, last_token=0) each step, exactly
like the 30b prefill path. The generated kcache2hbm steps rebuild the cache
from scratch; only the last token's AV output is consumed. This closes the
cumulative KV-cache exactness gap for contexts up to 32 tokens; longer windows
need chunked/per-slot address plans. No silent CPU fallback for attention core.
"""
import ctypes as C
import numpy as np
from runtime.cpp_math import PTR
from runtime.fa import DeviceFullAttention
from runtime.cpu_math import rms_norm, partial_rope

MAX_BATCH = 32


class BatchFullAttention(DeviceFullAttention):
    def __init__(self, provider, layer, q_norm, k_norm, max_tokens=2048,
                 ln_cpu_layers=-1, ln_device=None, npu_offload=False, offload=None):
        super().__init__(provider, layer, q_norm, k_norm, max_tokens,
                         ln_cpu_layers, ln_device, npu_offload, offload)
        lib = self.board.lib
        lib.q36_fa_batch_io.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int] + [PTR] * 8
        lib.q36_fa_batch_io.restype = C.c_int
        self.history = [[] for _ in range(6)]

    def reset(self):
        super().reset()
        for seq in self.history:
            seq.clear()

    def step(self, q_gate, k, v):
        qg = np.asarray(q_gate, dtype=np.float32).reshape(16, 512)
        qn = rms_norm(qg[:, :256], self.q_norm)
        kn = rms_norm(np.asarray(k, dtype=np.float32).reshape(2, 256), self.k_norm)
        q = partial_rope(qn[None, :, :], self.position)[0]
        kk = partial_rope(kn[None, :, :], self.position)[0]
        gate = qg[:, 256:]
        vv = np.asarray(v, dtype=np.float32).reshape(2, 256)
        parts = [q[:, :128], q[:, 128:], kk[:, :128], kk[:, 128:],
                 vv[:, :128], vv[:, 128:]]
        if self.position >= MAX_BATCH:
            raise ValueError('Batch attention needs chunked address plans beyond 32 tokens')
        # q0/q1 are [16,token,128] laid out token-major for each head group.
        # Generated [heads,token,128] storage is head-major with token rows
        # inside each head: flat index h*N*128 + t*128 + d.
        planes = []
        for idx, part in enumerate(parts):
            self.history[idx].append(part.copy())
            planes.append(np.ascontiguousarray(np.stack(self.history[idx], axis=1).ravel()))
        out0 = np.empty(2048 * (self.position + 1), dtype=np.float32)
        out1 = np.empty_like(out0)
        self.board._record_native(lambda: self.board.lib.q36_fa_batch_io(
            self.board.handle, self.board.io_handle, self.layer, self.position + 1,
            planes[0].ctypes.data_as(PTR), planes[2].ctypes.data_as(PTR),
            planes[1].ctypes.data_as(PTR), planes[3].ctypes.data_as(PTR),
            planes[4].ctypes.data_as(PTR), planes[5].ctypes.data_as(PTR),
            out0.ctypes.data_as(PTR), out1.ctypes.data_as(PTR)))
        if not (np.isfinite(out0).all() and np.isfinite(out1).all()):
            self.board.poisoned = True
            raise ValueError('Nonfinite batch attention output')
        off = self.position * 2048
        a = out0[off:off + 2048].reshape(16, 128)
        b = out1[off:off + 2048].reshape(16, 128)
        if self.npu_offload:
            context = self.offload.gate_mul(a.ravel(), b.ravel(), gate)
        else:
            g0 = 1.0 / (1.0 + np.exp(-gate[:, :128]))
            g1 = 1.0 / (1.0 + np.exp(-gate[:, 128:]))
            context = np.concatenate((a * g0, b * g1), axis=1).ravel()
        self.position += 1
        return context
