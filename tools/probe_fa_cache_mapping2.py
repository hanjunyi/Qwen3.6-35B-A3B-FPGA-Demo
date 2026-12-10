# Created by hanjunyi
"""Measure the cache engine's (head,dim,position) -> port0 local offset mapping.

Three NPU attention steps with position-tagged K/V values, then a full plane
dump to locate each written value. Diagnostic only, shared lock finite wait.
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
from runtime.cpp_math import PTR
from runtime.fpga_lock import FPGAInUseError

CHANNELS = 524288


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--layer', type=int, default=3)
    p.add_argument('--steps', type=int, default=3)
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    rng = np.random.default_rng(51)
    q_gate = rng.uniform(-.01, .01, 8192).astype(np.float32)
    seq = []
    for step in range(args.steps):
        k = np.zeros((2, 256), dtype=np.float32)
        v = np.zeros((2, 256), dtype=np.float32)
        for h in range(2):
            for d in range(256):
                k[h, d] = (1 + h * 256 + d) / 4096.0 + step * 0.5
                v[h, d] = -(1 + h * 256 + d) / 8192.0 - step * 0.5
        seq.append((k.ravel(), v.ravel()))
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'layer': args.layer,
              'steps': args.steps, 'checks': {}}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            board.lib.q36_fa_cache_dump_plane.argtypes = [C.c_void_p, C.c_void_p,
                                                           C.c_int, C.c_int, PTR]
            board.lib.q36_fa_cache_dump_plane.restype = C.c_int
            provider = FPGALinear(Assets(), board, slots=24)
            try:
                qn = np.ones(256, dtype=np.float32)
                npu = DeviceFullAttention(provider, args.layer, qn, qn, args.steps + 1)
                for step, (k, v) in enumerate(seq):
                    npu.step(q_gate, k, v)
                for slot in range(4):
                    plane = np.empty(CHANNELS, dtype=np.float32)
                    board._record_native(lambda s=slot, o=plane:
                        board.lib.q36_fa_cache_dump_plane(board.handle, board.io_handle,
                                                          args.layer, s, o.ctypes.data_as(PTR)))
                    np.save(str(output) + f'.slot{slot}.npy', plane)
                    report['checks'][f'slot{slot}'] = {'nonzero': int(np.count_nonzero(plane))}
                    print('slot', slot, 'nonzero', int(np.count_nonzero(plane)), flush=True)
            finally:
                provider.close()
    except BaseException as exc:
        report['status'] = 'ERROR'
        report['error'] = str(exc)
        raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
    # V cache (slot2) values are written verbatim, no norm/rope on host side.
    findings = {}
    plane = np.load(str(output) + '.slot2.npy')
    for step in range(args.steps):
        want = np.zeros((2, 128), dtype=np.float32)
        for h in range(2):
            for d in range(128):
                want[h, d] = -(1 + h * 256 + d) / 8192.0 - step * 0.5
        w = np.asarray(want, dtype=np.float16).astype(np.float32).ravel()
        rows = []
        for i in range(0, 256, 16):
            hits = np.flatnonzero(np.abs(plane - w[i]) < 1e-6)
            rows.append({'index': i, 'channels': hits[:6].tolist(), 'count': len(hits)})
        findings[f'position{step}'] = rows
    report['status'] = 'DIAGNOSTIC'
    report['findings'] = findings
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(findings, indent=2)[:3000], flush=True)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
