# Created by hanjunyi
"""Diagnostic for the cumulative KV-cache weight layout (audit item 4).

Host-managed cache plane: before the generated kcache2hbm/vcache2hbm steps
write the current position, preload the four cumulative cache storages with the
previously seen K/V using candidate (head,position,dim) -> channel mappings.
Whichever layout makes step1 match the CPU FullAttention reference is the
hardware's real weight layout. Diagnostic only: no production switch is added
until a layout is proven; shared lock, finite wait, no kill.
"""
import argparse
import ctypes as C
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.linear import FPGALinear
from runtime.fa import DeviceFullAttention
from runtime.cpu_math import FullAttention
from runtime.cpp_math import PTR
from runtime.fpga_lock import FPGAInUseError
from tools.test_fpga_mvm import metrics

CHANNELS = 2 * 2048 * 128
LAYOUTS = ('cache_engine_stride2', 'head_pos_dim', 'pos_head_dim', 'pos_dim_head', 'head_dim_pos', 'mvm_wt_stride')


def plane(values, layout):
    """values (2,128) -> flat 524288-channel q36_upload_feature input."""
    out = np.zeros(CHANNELS, dtype=np.float32)
    if layout == 'cache_engine_stride2':
        # Board-measured generated kcache2hbm layout (see runtime/fa_cumulative.py).
        for h in range(2):
            for d in range(128):
                g = (h * 4 + d // 32) * 128 + ((d // 16) & 1)
                out[g * 512 + d % 16] = values[h, d]
        return out
    if layout == 'mvm_wt_stride':
        # Derived from dlavm OHBM mvm_f16xf16 lowering: WT_HEAD_STRIDE=16384,
        # WT_BYTES_PER_CHOUT=4096 (=128 B/port/dim), positions split 64/port.
        # q36_upload_feature channel ch = g*512 + port*16 + lane maps to local
        # g*32+lane*2 on that port; idx_half = h*8192 + d*64 + (t%64).
        for h in range(2):
            for d in range(128):
                for t in range(2048):
                    idx = h * 8192 + d * 64 + (t % 64)
                    g, lane = divmod(idx, 16)
                    out[g * 512 + (t // 64) * 16 + lane] = values[h, d] if t == 0 else 0.0
        return out
    for h in range(2):
        for d in range(128):
            if layout == 'head_pos_dim':
                idx = h * 2048 * 128 + d
            elif layout == 'pos_head_dim':
                idx = h * 128 + d
            elif layout == 'pos_dim_head':
                idx = d * 2 + h
            else:
                idx = h * 128 * 2048 + d * 2048
            out[idx] = values[h, d]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--layer', type=int, default=3)
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    rng = np.random.default_rng(23)
    q_gate = rng.uniform(-.3, .3, 8192).astype(np.float32)
    seq = [(rng.uniform(-.3, .3, 512).astype(np.float32),
            rng.uniform(-.3, .3, 512).astype(np.float32)) for _ in range(2)]
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'layer': args.layer,
              'scope': 'host-managed cumulative cache weight layout candidates', 'layouts': {}}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            board.lib.q36_fa_cache_preload.argtypes = [C.c_void_p, C.c_void_p, C.c_int,
                                                        C.c_int, PTR, C.c_int]
            board.lib.q36_fa_cache_preload.restype = C.c_int
            provider = FPGALinear(Assets(), board, slots=24)
            try:
                qn = np.ones(256, dtype=np.float32)
                kn = np.ones(256, dtype=np.float32)
                for layout in LAYOUTS:
                    cpu = FullAttention(qn, kn, max_tokens=8)
                    npu = DeviceFullAttention(provider, args.layer, qn, kn, 8)
                    k0, v0 = seq[0]
                    expected = cpu.step(q_gate, k0, v0)
                    step0 = metrics(npu.step(q_gate, k0, v0), expected)
                    # Cumulative cache decoded like the CPU mixer: normalized K
                    # with partial RoPE, V as-is; only position 0 is valid.
                    from runtime.cpu_math import rms_norm, partial_rope
                    qg = q_gate.reshape(16, 512)
                    gate = qg[:, 256:]
                    kk = np.asarray(k0, dtype=np.float32).reshape(2, 256)
                    knorm = partial_rope(rms_norm(kk, kn)[None, :, :], 0)[0]
                    vv = np.asarray(v0, dtype=np.float32).reshape(2, 256)
                    halves = [knorm[:, :128], knorm[:, 128:], vv[:, :128], vv[:, 128:]]
                    for slot, half in enumerate(halves):
                        board._record_native(lambda s=slot, x=plane(half, layout):
                            board.lib.q36_fa_cache_preload(board.handle, board.io_handle,
                                                           args.layer, s,
                                                           x.ctypes.data_as(PTR), CHANNELS))
                    k1, v1 = seq[1]
                    expected = cpu.step(q_gate, k1, v1)
                    step1 = metrics(npu.step(q_gate, k1, v1), expected)
                    report['layouts'][layout] = {'step0': step0, 'step1': step1}
                    print(layout, 'step1 relative_l2', step1['relative_l2'], flush=True)
            finally:
                provider.close()
    except BaseException as exc:
        report['status'] = 'ERROR'
        report['error'] = str(exc)
        raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
    best = min(LAYOUTS, key=lambda k: report['layouts'][k]['step1']['relative_l2'])
    report['status'] = 'DIAGNOSTIC'
    report['best_layout'] = best
    report['proven'] = report['layouts'][best]['step1']['relative_l2'] < .02
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'best_layout': best, 'proven': report['proven']}, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
