# Created by hanjunyi
"""Same-board check of host-managed cumulative attention (audit item 4).

CPU FullAttention vs BatchFullAttention on identical varying synthetic inputs:
the NPU graph is re-run each step with all seen Q/K/V (token=N, last_token=0),
so no cumulative hardware cache state is trusted. FP16-level agreement on every
step proves the generated-step scheduling analogue of 30b's per-slot plans.
Shared lock, finite wait, no kill, no default change.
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
from runtime.fa_batch import BatchFullAttention
from runtime.cpu_math import FullAttention
from runtime.fpga_lock import FPGAInUseError
from tools.test_fpga_mvm import metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--steps', type=int, default=4)
    p.add_argument('--layer', type=int, default=3)
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= args.steps <= 32 or args.layer not in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39):
        raise ValueError('Invalid layer or step count')
    rng = np.random.default_rng(7)
    q_gate = rng.uniform(-.3, .3, 8192).astype(np.float32)
    seq = [(rng.uniform(-.3, .3, 512).astype(np.float32),
            rng.uniform(-.3, .3, 512).astype(np.float32)) for _ in range(args.steps)]
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'layer': args.layer,
              'scope': 'CPU FullAttention vs generated-step batch NPU attention',
              'checks': []}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            provider = FPGALinear(Assets(), board, slots=24)
            try:
                qn = np.ones(256, dtype=np.float32)
                cpu = FullAttention(qn, qn, max_tokens=args.steps + 1)
                npu = BatchFullAttention(provider, args.layer, qn, qn, args.steps + 1)
                for step, (k, v) in enumerate(seq):
                    expected = cpu.step(q_gate, k, v)
                    actual = npu.step(q_gate, k, v)
                    check = {'step': step, **metrics(actual, expected)}
                    report['checks'].append(check)
                    print(json.dumps(check), flush=True)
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
    passed = all(c['relative_l2'] < .02 and c['finite'] for c in report['checks'])
    report['status'] = 'PASS' if passed else 'FAIL'
    report['worst_relative_l2'] = max(c['relative_l2'] for c in report['checks'])
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'worst_relative_l2': report['worst_relative_l2']},
                     indent=2), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
