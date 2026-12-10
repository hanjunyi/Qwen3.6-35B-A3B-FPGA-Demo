# Created by hanjunyi
"""Same-board numeric probe for the three new NPU attention primitives.

Deterministic synthetic inputs: 512-wide padded RMSNorm, qwen partial-RoPE64
(pair permutation + analytic pew plane) and 8192-channel sigmoid gate * context.
Determines the hardware qwen rotation convention from the board itself, so no
RTL/bitstream change or guess is needed. Diagnostic only: no threshold relaxation,
no process kill, no lock bypass, finite FPGA wait.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.fpga import FPGA
from runtime.fa_offload import FAOffload, pew_table, verify_fa_offload_manifest
from runtime.cpu_math import rms_norm
from runtime.fpga_lock import FPGAInUseError
from tools.test_fpga_mvm import metrics


def rope_reference(a, position, sign):
    freq = np.float32(position) / (np.float32(1e7) ** (np.arange(0, 64, 2, dtype=np.float32) / np.float32(64)))
    cos = np.tile(np.cos(freq), 2).astype(np.float32)
    sin = (sign * np.tile(np.sin(freq), 2)).astype(np.float32)
    rot = a[..., :64]
    rotated = np.concatenate((-rot[..., 32:], rot[..., :32]), axis=-1)
    out = a.copy()
    out[..., :64] = rot * cos + rotated * sin
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float32)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--wait-seconds', type=float, default=20)
    p.add_argument('--sin-sign', type=int, default=1, choices=[-1, 1])
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    verify_fa_offload_manifest()
    rng = np.random.default_rng(31)
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING',
              'scope': 'board numeric probe of generated_fa_offload graphs',
              'sin_sign': args.sin_sign, 'checks': {}}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            offload = FAOffload(board, sin_sign=args.sin_sign)
            q = rng.uniform(-.4, .4, (16, 256)).astype(np.float32)
            k = rng.uniform(-.4, .4, (2, 256)).astype(np.float32)
            qg = rng.uniform(-.05, .05, 256).astype(np.float32)
            kg = rng.uniform(-.05, .05, 256).astype(np.float32)
            report['checks']['qnorm'] = metrics(offload.qnorm(q, qg).ravel(), rms_norm(q, qg).ravel())
            report['checks']['knorm'] = metrics(offload.knorm(k, kg).ravel(), rms_norm(k, kg).ravel())
            a16 = rng.uniform(-.4, .4, (16, 128)).astype(np.float32)
            a16[:, 64:] = 0.0
            a2 = rng.uniform(-.4, .4, (2, 128)).astype(np.float32)
            a2[:, 64:] = 0.0
            rope = {}
            for pos in (0, 3, 17):
                for heads, data in ((16, a16), (2, a2)):
                    actual = offload.rope(data, heads, pos).reshape(heads, 128)
                    rope[f'pos{pos}_heads{heads}'] = {
                        'cpu_plus': metrics(actual.ravel(), rope_reference(data, pos, 1).ravel()),
                        'cpu_minus': metrics(actual.ravel(), rope_reference(data, pos, -1).ravel()),
                    }
            report['checks']['rope'] = rope
            out0 = rng.uniform(-.5, .5, 2048).astype(np.float32)
            out1 = rng.uniform(-.5, .5, 2048).astype(np.float32)
            gate = rng.uniform(-3., 3., (16, 256)).astype(np.float32)
            ctx = np.concatenate((out0.reshape(16, 128), out1.reshape(16, 128)), axis=1)
            expected = (ctx * sigmoid(gate)).ravel()
            report['checks']['gate_mul'] = metrics(offload.gate_mul(out0, out1, gate), expected)
            report['launches'] = board.lib.q36_launches(board.handle)
            report['offload_calls'] = offload.calls
    except BaseException as exc:
        report['status'] = 'ERROR'
        report['error'] = str(exc)
        raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
    plus = [v['cpu_plus']['relative_l2'] for v in report['checks']['rope'].values()]
    minus = [v['cpu_minus']['relative_l2'] for v in report['checks']['rope'].values()]
    report['status'] = 'DIAGNOSTIC'
    report['hardware_rope_convention'] = 'cpu_plus' if np.mean(plus) < np.mean(minus) else 'cpu_minus'
    report['mean_rope_relative_l2'] = {'cpu_plus': float(np.mean(plus)), 'cpu_minus': float(np.mean(minus))}
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'checks'}, indent=2), flush=True)
    print(json.dumps(report['checks'], indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
