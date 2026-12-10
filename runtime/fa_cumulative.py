# Created by hanjunyi
"""Host-managed cumulative KV cache attention (audit item 4 candidate).

The generated q36_fa_cumulative graph has no kcache2hbm/vcache2hbm steps: four
cumulative cache tensors are its weight inputs, so the host owns both the
address plan and the contents. This is the CSR-only analogue of 30b's
per-position address plans plus generated-step scheduling. RESEARCH_ONLY:
bit-exactness against the CPU mixer is not yet proven.
"""
import ctypes as C
import hashlib
import json
from pathlib import Path
import numpy as np
from runtime.cpp_math import PTR
from runtime.fa import DeviceFullAttention
from runtime.cpu_math import rms_norm, partial_rope

ROOT = Path(__file__).resolve().parents[1]
MAX_TOKEN, KV_HEADS, DIM = 2048, 2, 128
PLANE_CHANNELS = KV_HEADS * MAX_TOKEN * DIM


def verify_fa_cumulative_manifest():
    path = ROOT / 'generated_fa_cumulative/manifest_fa_cumulative.json'
    if not path.exists():
        raise FileNotFoundError('generated_fa_cumulative missing; export Compiler output_fa_cumulative first')
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != 'q36-fa-cumulative-v1':
        raise ValueError('Unsupported cumulative attention manifest')
    graph = manifest['graph']
    header = ROOT / 'generated_fa_cumulative' / graph['header']
    if hashlib.sha256(header.read_bytes()).hexdigest() != graph['sha256']:
        raise ValueError('Cumulative attention header fingerprint mismatch')
    if manifest['cache']['shape'] != [KV_HEADS, MAX_TOKEN, DIM]:
        raise ValueError('Unexpected cumulative cache shape')
    return manifest


LAYOUTS = ('cache_engine_stride2', 'cache_engine_stride', 'cache_hw_stride', 'mvm_wt_stride', 'head_pos_dim', 'head_dim_pos', 'pos_head_dim', 'dim_pos_head')


def pack_cache_plane(cache, layout='mvm_wt_stride'):
    """(2,2048,128) FP32 -> 524288-channel q36_upload_feature input.

    Derived from dlavm OHBM mvm_f16xf16 lowering: WT_HEAD_STRIDE=16384,
    WT_BYTES_PER_CHOUT=4096 (128 B/port/dim), positions split 64/port;
    q36_upload_feature channel ch = g*512 + port*16 + lane maps to local
    g*32+lane*2 on that port, so idx_half = h*8192 + d*64 + (t%64) and
    port = t//64, g,lane = divmod(idx_half,16).
    """
    if layout not in LAYOUTS:
        raise ValueError('Unknown cumulative cache layout: ' + str(layout))
    a = np.asarray(cache, dtype=np.float32).reshape(KV_HEADS, MAX_TOKEN, DIM)
    out = np.zeros(PLANE_CHANNELS, dtype=np.float32)
    if layout == 'cache_engine_stride2':
        # Board-measured over 40 positions: each 32-position group consumes two
        # 512-channel rows (dims 0..15 / 16..31), port = t%32, lane = d%16.
        # g = (h*4+d//32)*128 + ((d//16)&1) + 2*(t//32); bijective over
        # 2 heads x 2048 positions x 128 dims = 524288 channels.
        heads, slots, dims = np.indices((KV_HEADS, MAX_TOKEN, DIM))
        g = (heads * 4 + dims // 32) * 128 + ((dims // 16) & 1) + 2 * (slots // 32)
        port = slots % 32
        lane = dims % 16
        out[(g * 512 + port * 16 + lane).ravel()] = a.ravel()
        return np.ascontiguousarray(out)
    if layout == 'cache_engine_stride':
        # Board-measured generated kcache2hbm layout, consistent with dlavm
        # kvcache.py strides (head 16384 B, line 4096 B) and 30b hbm_cache
        # stride 0x10000 for 4 heads (0x8000 for our 2 heads):
        # port = t%32, local row g = (h*4+d//32)*128 + ((d//16)&1) + t//32,
        # lane = d%16, channel ch = g*512 + port*16 + lane.
        heads, slots, dims = np.indices((KV_HEADS, MAX_TOKEN, DIM))
        g = (heads * 4 + dims // 32) * 128 + ((dims // 16) & 1) + slots // 32
        port = slots % 32
        lane = dims % 16
        ch = g * 512 + port * 16 + lane
        out[ch.ravel()] = a.ravel()
        return np.ascontiguousarray(out)
    if layout == 'cache_hw_stride':
        # Derived from dlavm kvcache.py + mvm.py lowering and the 30b generated
        # header: feature_out_head_stride=16384 B/head, 8 B per key per port,
        # port p carries dims p*4..p*4+3, so local byte offset is
        # base + h*16384 + t*8 + (d%4)*2 on port d//4.
        # q36_upload_feature channel ch = g*512 + p*16 + lane maps to local
        # g*32+lane*2 on port p, hence g=h*512+t//4, p=d//4,
        # lane=4*(t%4)+d%4 (a bijection over 2*2048*128 values).
        heads, slots, dims = np.indices((KV_HEADS, MAX_TOKEN, DIM))
        g = heads * 512 + slots // 4
        port = dims // 4
        lane = 4 * (slots % 4) + dims % 4
        out[(g * 512 + port * 16 + lane).ravel()] = a.ravel()
        return np.ascontiguousarray(out)
    if layout != 'mvm_wt_stride':
        heads, slots, dims = np.indices((KV_HEADS, MAX_TOKEN, DIM))
        if layout == 'head_pos_dim': ch = heads * MAX_TOKEN * DIM + slots * DIM + dims
        elif layout == 'head_dim_pos': ch = heads * DIM * MAX_TOKEN + dims * MAX_TOKEN + slots
        elif layout == 'pos_head_dim': ch = slots * KV_HEADS * DIM + heads * DIM + dims
        else: ch = dims * MAX_TOKEN * KV_HEADS + slots * KV_HEADS + heads
        out[ch.ravel()] = a.ravel()
        return np.ascontiguousarray(out)
    heads, dims, slots = np.indices((KV_HEADS, DIM, MAX_TOKEN))
    half = heads * 8192 + dims * 64 + (slots % 64)
    g, lane = np.divmod(half, 16)
    channels = g * 512 + (slots // 64) * 16 + lane
    out[channels.ravel()] = a.transpose(0, 2, 1).ravel()
    return np.ascontiguousarray(out)


class CumulativeFullAttention(DeviceFullAttention):
    def __init__(self, provider, layer, q_norm, k_norm, max_tokens=2048,
                 ln_cpu_layers=-1, ln_device=None, npu_offload=False, offload=None,
                 cache_layout='mvm_wt_stride'):
        super().__init__(provider, layer, q_norm, k_norm, max_tokens,
                         ln_cpu_layers, ln_device, npu_offload, offload)
        verify_fa_cumulative_manifest()
        lib = self.board.lib
        lib.q36_fa_cumulative_io.argtypes = [C.c_void_p, C.c_void_p, C.c_int] + [PTR] * 8
        lib.q36_fa_cumulative_io.restype = C.c_int
        self.cache_layout = cache_layout
        self.cache = [np.zeros((KV_HEADS, MAX_TOKEN, DIM), dtype=np.float32) for _ in range(4)]

    def reset(self):
        super().reset()
        for plane in self.cache:
            plane.fill(0.0)

    def step(self, q_gate, k, v):
        qg = np.asarray(q_gate, dtype=np.float32).reshape(16, 512)
        qn = rms_norm(qg[:, :256], self.q_norm)
        kn = rms_norm(np.asarray(k, dtype=np.float32).reshape(2, 256), self.k_norm)
        q = partial_rope(qn[None, :, :], self.position)[0]
        kk = partial_rope(kn[None, :, :], self.position)[0]
        gate = qg[:, 256:]
        vv = np.asarray(v, dtype=np.float32).reshape(2, 256)
        halves = [q[:, :128], q[:, 128:], kk[:, :128], kk[:, 128:],
                  vv[:, :128], vv[:, 128:]]
        if self.position >= MAX_TOKEN:
            raise ValueError('Cumulative cache exceeds MAX_TOKEN')
        for plane, half in zip(self.cache, halves[2:]):
            plane[:, self.position, :] = half
        packed = [pack_cache_plane(plane, self.cache_layout) for plane in self.cache]
        out0 = np.empty(2048, dtype=np.float32)
        out1 = np.empty(2048, dtype=np.float32)
        self.board._record_native(lambda: self.board.lib.q36_fa_cumulative_io(
            self.board.handle, self.board.io_handle, self.position,
            np.ascontiguousarray(halves[0]).ctypes.data_as(PTR),
            np.ascontiguousarray(halves[1]).ctypes.data_as(PTR),
            packed[0].ctypes.data_as(PTR), packed[1].ctypes.data_as(PTR),
            packed[2].ctypes.data_as(PTR), packed[3].ctypes.data_as(PTR),
            out0.ctypes.data_as(PTR), out1.ctypes.data_as(PTR)))
        if not (np.isfinite(out0).all() and np.isfinite(out1).all()):
            self.board.poisoned = True
            raise ValueError('Nonfinite cumulative attention output')
        gated0 = out0.reshape(16, 128) * (1.0 / (1.0 + np.exp(-gate[:, :128])))
        gated1 = out1.reshape(16, 128) * (1.0 / (1.0 + np.exp(-gate[:, 128:])))
        self.position += 1
        return np.concatenate((gated0, gated1), axis=1).ravel()
