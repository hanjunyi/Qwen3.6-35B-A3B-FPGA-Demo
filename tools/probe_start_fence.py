# Created by hanjunyi
"""Preflight smoke for the default flush posted-write start fence.

Engineering5 relies on QDMA/AUX completion fences and frozen PDI/ELF instead of
a per-start fixed host wait. This probe gives our XDMA path an explicit board
check: repeatedly launch a small generated norm graph with the flush fence,
verify numeric output, launch count and absence of stale done/timeouts, then
compare per-launch host cost with the fixed/100us fallback. Shared lock, finite
wait, no process kill, no bitstream/driver change.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.fpga import FPGA
from runtime.fa_offload import FAOffload, verify_fa_offload_manifest
from runtime.cpu_math import rms_norm
from runtime.fpga_lock import FPGAInUseError
from tools.test_fpga_mvm import metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--launches', type=int, default=200)
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if not 10 <= args.launches <= 5000:
        raise ValueError('--launches must be 10..5000')
    verify_fa_offload_manifest()
    rng = np.random.default_rng(51)
    k = rng.uniform(-.3, .3, (2, 256)).astype(np.float32)
    gain = rng.uniform(-.04, .04, 256).astype(np.float32)
    expected = rms_norm(k, gain).ravel()
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'launches_requested': args.launches,
              'scope': 'flush posted-write start fence preflight vs fixed/100us'}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            offload = FAOffload(board)
            results = {}
            for mode in ('flush', 'fixed'):
                board.set_start_guard_mode(mode)
                board.set_start_guard_us(100)
                before = int(board.lib.q36_launches(board.handle))
                tick = time.perf_counter()
                worst = 0.0
                for _ in range(args.launches):
                    got = offload.knorm(k, gain).ravel()
                    worst = max(worst, metrics(got, expected)['relative_l2'])
                seconds = time.perf_counter() - tick
                after = int(board.lib.q36_launches(board.handle))
                results[mode] = {'launches': after - before, 'seconds': seconds,
                                 'seconds_per_launch': seconds / args.launches,
                                 'worst_relative_l2': worst}
            report['modes'] = results
            report['board_stats'] = board.stats
    except BaseException as exc:
        report['status'] = 'ERROR'
        report['error'] = str(exc)
        raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
    ok = (all(r['launches'] == args.launches and r['worst_relative_l2'] < .02
              for r in results.values())
          and results['flush']['seconds_per_launch'] < results['fixed']['seconds_per_launch'])
    report['status'] = 'PASS' if ok else 'FAIL'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
