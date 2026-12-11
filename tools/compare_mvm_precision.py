# Created by hanjunyi
"""Single-layer MVM numeric precision: real NPU provider vs CPU FP32 dequant.

Same quantized INT4 weight, same FP16 input, same binary input scaling. The NPU
path is FPGALinear.__call__ (hardware INT4 MVM, FP16 group scales, hardware
reduction, FP16 output); the CPU path is CPULinear.__call__ (FP32 dequantized
GEMM then FP16 rounding). Quantifies the per-operator error behind the hidden
distribution shift. Shared lock finite wait, no kill, no default change.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.linear import FPGALinear, CPULinear
from runtime.fpga_lock import FPGAInUseError
from tools.test_fpga_mvm import metrics

CASES = [('block00.linear_attn.in_proj_a', 2048, 32),
         ('block00.linear_attn.in_proj_qkv', 2048, 8192),
         ('block03.self_attn.q_proj', 2048, 8192),
         ('block00.mlp.gate', 2048, 256)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'cases': [],
              'scope': 'single-layer NPU INT4 MVM vs CPU FP32 dequant GEMM'}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            assets = Assets()
            fpga = FPGALinear(assets, board, slots=24)
            cpu = CPULinear(assets)
            rng = np.random.default_rng(91)
            try:
                for name, chin, chout in CASES:
                    x = rng.normal(0, .1, chin).astype(np.float16).astype(np.float32)
                    actual = fpga(name, x, chin, chout)
                    expected = cpu(name, x, chin, chout)
                    check = {'name': name, 'chin': chin, 'chout': chout,
                             **metrics(actual, expected)}
                    report['cases'].append(check)
                    print(json.dumps(check), flush=True)
            finally:
                fpga.close()
    except BaseException as exc:
        report['status'] = 'ERROR'; report['error'] = str(exc); raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
    report['status'] = 'DIAGNOSTIC'
    report['worst_relative_l2'] = max(c['relative_l2'] for c in report['cases'])
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'],
                      'worst_relative_l2': report['worst_relative_l2']}, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
