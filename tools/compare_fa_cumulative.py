# Created by hanjunyi
"""Same-board check of the host-managed cumulative attention graph (item 4).

CPU FullAttention vs CumulativeFullAttention on identical varying synthetic
inputs; reports per-step hidden metrics. Step0 FP16-exact and step1 close to
CPU would prove the per-position address plan; otherwise it stays a diagnostic
candidate. Shared FPGA lock, finite wait, no kill, no default change.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.linear import FPGALinear
from runtime.fa_cumulative import (CumulativeFullAttention, LAYOUTS,
                                  verify_fa_cumulative_manifest)
from runtime.cpu_math import FullAttention
from runtime.fpga_lock import FPGAInUseError
from tools.test_fpga_mvm import metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--steps', type=int, default=4)
    p.add_argument('--layer', type=int, default=3)
    p.add_argument('--wait-seconds', type=float, default=20)
    p.add_argument('--layouts', default='', help='Comma-separated cache layouts (default: all)')
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= args.steps <= 32 or args.layer not in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39):
        raise ValueError('Invalid layer or step count')
    verify_fa_cumulative_manifest()
    rng = np.random.default_rng(7)
    q_gate = rng.uniform(-.3, .3, 8192).astype(np.float32)
    seq = [(rng.uniform(-.3, .3, 512).astype(np.float32),
            rng.uniform(-.3, .3, 512).astype(np.float32)) for _ in range(args.steps)]
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'layer': args.layer,
              'scope': 'CPU FullAttention vs host-managed cumulative NPU graph',
              'status_note': 'DIAGNOSTIC candidate for audit item 4', 'checks': {}}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            provider = FPGALinear(Assets(), board, slots=24)
            try:
                qn = np.ones(256, dtype=np.float32)
                kn = np.ones(256, dtype=np.float32)
                layouts = ([x for x in args.layouts.split(',') if x] if args.layouts else list(LAYOUTS))
                for layout in layouts:
                    cpu = FullAttention(qn, kn, max_tokens=args.steps + 1)
                    npu = CumulativeFullAttention(provider, args.layer, qn, kn, args.steps + 1,
                                                  cache_layout=layout)
                    checks = []
                    for step, (k, v) in enumerate(seq):
                        expected = cpu.step(q_gate, k, v)
                        actual = npu.step(q_gate, k, v)
                        check = {'step': step, **metrics(actual, expected)}
                        checks.append(check)
                        print(layout, json.dumps(check), flush=True)
                    report['checks'][layout] = checks
                report['launches'] = int(board.lib.q36_launches(board.handle))
            finally:
                provider.close()
    except BaseException as exc:
        report['status'] = 'ERROR'
        report['error'] = str(exc)
        raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
    divergent = {layout: [c['step'] for c in checks if c['relative_l2'] >= .01]
                 for layout, checks in report['checks'].items()}
    report['status'] = 'DIAGNOSTIC'
    report['first_divergent_step'] = {k: (v[0] if v else None) for k, v in divergent.items()}
    report['proven'] = any(not v for v in divergent.values())
    report['proven_layouts'] = [k for k, v in divergent.items() if not v]
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'proven': report['proven'], 'first_divergent_step': report['first_divergent_step']},
                     indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
