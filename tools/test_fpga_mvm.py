# Created by hanjunyi
"""Real board numerical gate. Synthetic signed/scaled MVM first, assets next."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.layout import pack_weight, unpack_weight
from runtime.fpga import FPGA


def metrics(actual, expected):
    diff = actual - expected
    norm = float(np.linalg.norm(expected))
    return {'cosine': float(np.dot(actual, expected) / max(float(np.linalg.norm(actual)) * norm, 1e-30)),
            'relative_l2': float(np.linalg.norm(diff) / max(norm, 1e-30)),
            'max_abs': float(np.max(np.abs(diff))), 'finite': bool(np.isfinite(actual).all())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--real', action='store_true')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    from runtime.host_policy import bind_cpu
    bind_cpu()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {'created_by': 'hanjunyi', 'cpu': sorted(os.sched_getaffinity(0)), 'cases': [], 'status': 'RUNNING'}
    rng = np.random.default_rng(36)
    try:
        with FPGA() as board:
            cases = [('synthetic128', 128, 512), ('synthetic2048', 2048, 512), ('synthetic4096', 4096, 2048)]
            if args.real:
                cases += [('block00.linear_attn.in_proj_a', 2048, 32),
                          ('block00.linear_attn.in_proj_qkv', 2048, 8192),
                          ('block00.mlp.experts.0.gate_proj', 2048, 512)]
            for name, i, o in cases:
                if name.startswith('synthetic'):
                    q = rng.integers(-7, 8, (o, i), dtype=np.int32)
                    s = rng.uniform(.005, .03, (o, i // 128)).astype(np.float16)
                else:
                    from runtime.assets import Assets
                    q, s = Assets().source(name, i, o)
                x = rng.normal(0, .1, i).astype(np.float16)
                packed = pack_weight(q, s)
                qi, si = unpack_weight(packed, o, i)
                np.testing.assert_array_equal(qi, q)
                np.testing.assert_array_equal(si, s)
                board.upload(packed, 0x00100000)
                weight = q.astype(np.float32) * np.repeat(s.astype(np.float32), 128, axis=1)
                expected = weight @ x.astype(np.float32)
                actual = board.mvm(x, i, o, 0x00100000)
                m = metrics(actual, expected)
                m.update({'name': name, 'chin': i, 'chout': o})
                m['pass'] = m['finite'] and m['cosine'] > .999 and m['relative_l2'] < .03
                report['cases'].append(m)
                print(json.dumps(m), flush=True)
                if not m['pass']:
                    raise RuntimeError('MVM numerical gate failed: ' + name)
            report['device_stats'] = board.stats
            report['launches'] = int(board.lib.q36_launches(board.handle))
        report['status'] = 'PASS'
    except BaseException as exc:
        report['status'] = 'FAIL'
        report['error'] = str(exc)
        raise
    finally:
        output.write_text(json.dumps(report, indent=2) + '\n')

if __name__ == '__main__':
    main()
