# Created by hanjunyi
"""Reproducible cumulative KV-cache gap diagnostic for the NPU attention path.

Runs CPU FullAttention and DeviceFullAttention on identical varying synthetic
inputs for one full-attention layer, reporting per-step hidden metrics. This is
a diagnostic, not an accuracy gate: step0 is FP16-exact, step1+ exposes the
30b-style per-slot address-plan gap still pending for the NPU KV cache. Uses
the shared FPGA lock with a finite wait; never kills a process or bypasses it.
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
from runtime.fa import DeviceFullAttention
from runtime.cpu_math import FullAttention
from runtime.fpga_lock import FPGAInUseError
from tools.test_fpga_mvm import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--layer', type=int, default=3)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--wait-seconds', type=float, default=20)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= args.steps <= 64 or args.layer not in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39):
        raise ValueError('Invalid full-attention layer or step count')
    rng = np.random.default_rng(7)
    q_gate = rng.uniform(-.3, .3, 8192).astype(np.float32)
    seq = [(rng.uniform(-.3, .3, 512).astype(np.float32),
            rng.uniform(-.3, .3, 512).astype(np.float32)) for _ in range(args.steps)]
    report = {'created_by': 'hanjunyi', 'layer': args.layer, 'status': 'RUNNING',
              'scope': 'CPU FullAttention vs NPU q36_fa_full, varying synthetic inputs',
              'checks': []}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            provider = FPGALinear(Assets(), board, slots=24)
            try:
                qn = np.ones(256, dtype=np.float32)
                kn = np.ones(256, dtype=np.float32)
                cpu = FullAttention(qn, kn, max_tokens=args.steps + 1)
                npu = DeviceFullAttention(provider, args.layer, qn, kn, args.steps + 1)
                for step, (k, v) in enumerate(seq):
                    expected = cpu.step(q_gate, k, v)
                    actual = npu.step(q_gate, k, v)
                    check = {'step': step, **metrics(actual, expected)}
                    report['checks'].append(check)
                    print(json.dumps(check), flush=True)
            finally:
                provider.close()
        divergent = [c['step'] for c in report['checks'] if c['relative_l2'] >= .01]
        report.update(status='DIAGNOSTIC', first_divergent_step=divergent[0] if divergent else None,
                      step0_relative_l2=report['checks'][0]['relative_l2'])
    except BaseException as exc:
        report['status'] = 'ERROR'
        report['error'] = str(exc)
        raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
    if report['status'] != 'DIAGNOSTIC':
        raise SystemExit(1)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
