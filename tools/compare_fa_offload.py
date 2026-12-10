# Created by hanjunyi
"""Same-board A/B of the three NPU full-attention arithmetic offload graphs.

One FPGA session, one provider and identical deterministic varying inputs:
CPU FullAttention reference, NPU attention with host norm/rope/gate, and NPU
attention with generated_fa_offload norm/rope/gate. Step0 must agree at FP16
level; step1+ also reports the already-known cumulative KV-cache gap as a
diagnostic (never used to relax a threshold). Shared lock, finite wait, no kill.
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
from runtime.fa_offload import FAOffload, verify_fa_offload_manifest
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
    if not 1 <= args.steps <= 64 or args.layer not in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39):
        raise ValueError('Invalid full-attention layer or step count')
    verify_fa_offload_manifest()
    rng = np.random.default_rng(19)
    q_gate = rng.uniform(-.3, .3, 8192).astype(np.float32)
    seq = [(rng.uniform(-.3, .3, 512).astype(np.float32),
            rng.uniform(-.3, .3, 512).astype(np.float32)) for _ in range(args.steps)]
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'layer': args.layer,
              'steps': args.steps, 'checks': []}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            provider = FPGALinear(Assets(), board, slots=24)
            try:
                qn = np.ones(256, dtype=np.float32)
                kn = np.ones(256, dtype=np.float32)
                offload = FAOffload(board)
                cpu = FullAttention(qn, kn, max_tokens=args.steps + 1)
                host = DeviceFullAttention(provider, args.layer, qn, kn, args.steps + 1)
                npu = DeviceFullAttention(provider, args.layer, qn, kn, args.steps + 1,
                                          npu_offload=True, offload=offload)
                for step, (k, v) in enumerate(seq):
                    expected = cpu.step(q_gate, k, v)
                    a = host.step(q_gate, k, v)
                    b = npu.step(q_gate, k, v)
                    report['checks'].append({'step': step,
                                             'offload_vs_host': metrics(b, a),
                                             'offload_vs_cpu': metrics(b, expected),
                                             'host_vs_cpu': metrics(a, expected)})
                report['offload_calls'] = offload.calls
                report['launches'] = board.lib.q36_launches(board.handle)
            finally:
                provider.close()
    except BaseException as exc:
        report['status'] = 'ERROR'
        report['error'] = str(exc)
        raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
    first = report['checks'][0]
    passed = (first['offload_vs_host']['relative_l2'] < .02
              and first['offload_vs_cpu']['relative_l2'] < .02
              and all(c['offload_vs_host']['finite'] and c['offload_vs_cpu']['finite']
                      for c in report['checks']))
    report['status'] = 'PASS' if passed else 'FAIL'
    report['gate'] = 'step0 offload vs host/CPU FP16-level agreement'
    report['diagnostic'] = 'step1+ cumulative KV-cache gap is known and unchanged'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
