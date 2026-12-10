# Created by hanjunyi
"""Measure the generated cache engine's HBM layout on the board (item 4).

Write recognizable K/V values through q36_fa_full's generated kcache2hbm step,
dump the whole cache storage in q36_upload_feature channel order, and locate
each known value to derive (head,dim,position) -> channel mapping. Read-only
diagnostic: shared lock finite wait, no default change, no kill.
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
from runtime.cpu_math import rms_norm, partial_rope
from runtime.cpp_math import PTR
from runtime.fpga_lock import FPGAInUseError

CHANNELS = 524288


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--layer', type=int, default=3)
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    # Distinct FP16-representable K/V values so locations are unambiguous.
    k = np.zeros((2, 256), dtype=np.float32)
    v = np.zeros((2, 256), dtype=np.float32)
    for h in range(2):
        for d in range(256):
            k[h, d] = (1 + h * 256 + d) / 4096.0
            v[h, d] = -(1 + h * 256 + d) / 8192.0
    q_gate = np.zeros(8192, dtype=np.float32)
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'layer': args.layer,
              'scope': 'board-measured kcache2hbm HBM layout', 'checks': {}}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            board.lib.q36_fa_cache_dump_plane.argtypes = [C.c_void_p, C.c_void_p,
                                                           C.c_int, C.c_int, PTR]
            board.lib.q36_fa_cache_dump_plane.restype = C.c_int
            provider = FPGALinear(Assets(), board, slots=24)
            try:
                qn = np.ones(256, dtype=np.float32)
                kn = np.ones(256, dtype=np.float32)
                npu = DeviceFullAttention(provider, args.layer, qn, kn, 8)
                npu.step(q_gate, k.ravel(), v.ravel())
                kk = partial_rope(rms_norm(k, kn)[None, :, :], 0)[0]
                halves = [kk[:, :128], kk[:, 128:], v[:, :128], v[:, 128:]]
                for slot, half in enumerate(halves):
                    plane = np.empty(CHANNELS, dtype=np.float32)
                    board._record_native(lambda s=slot, o=plane:
                        board.lib.q36_fa_cache_dump_plane(board.handle, board.io_handle,
                                                          args.layer, s, o.ctypes.data_as(PTR)))
                    want = np.asarray(half, dtype=np.float16).astype(np.float32).ravel()
                    found = {}
                    for h in range(2):
                        for d in range(128):
                            target = want[h * 128 + d]
                            hits = np.flatnonzero(np.abs(plane - target) < 1e-6)
                            if len(hits) == 1:
                                found[f'{h}_{d}'] = int(hits[0])
                    report['checks'][f'slot{slot}'] = {
                        'unique_locations': len(found),
                        'sample': dict(list(found.items())[:8]),
                        'channel_min': min(found.values()) if found else None,
                        'channel_max': max(found.values()) if found else None}
                    print('slot', slot, 'unique', len(found), 'sample', dict(list(found.items())[:4]), flush=True)
                    np.save(str(output) + f'.slot{slot}.npy', plane)
            finally:
                provider.close()
    except BaseException as exc:
        report['status'] = 'ERROR'
        report['error'] = str(exc)
        raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
    report['status'] = 'DIAGNOSTIC'
    output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
