# Created by hanjunyi
"""Same-FPGA comparison of numpy FullAttention vs generated NPU attention.

Teacher-forced tokens on one full-attention layer, identical FPGA projections
and MoE. Reports hidden/state/routes exactness and timing; no threshold is
relaxed. Busy hardware stops the run via the shared lock with a finite wait.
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
from runtime.model import Decoder
from runtime.host_policy import bind_cpu
from runtime.fpga_lock import FPGAInUseError
from tools.test_fpga_mvm import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--layer', type=int, default=3)
    parser.add_argument('--tokens', type=int, default=8)
    parser.add_argument('--wait-seconds', type=float, default=20)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if args.layer not in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39) or not 1 <= args.tokens <= 128:
        raise ValueError('layer must be a full-attention layer, tokens1..128')
    bind_cpu()
    assets = Assets()
    ids = [108386, 3837, 3709, 109266, 6115, 103724, 95974, 96359]
    report = {'created_by': 'hanjunyi', 'layer': args.layer,
              'scope': 'same-FPGA numpy FullAttention vs NPU q36_fa_full',
              'status': 'RUNNING', 'checks': []}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            provider = FPGALinear(assets, board, slots=24)
            try:
                reference = Decoder(assets, provider, [args.layer], gdn_backend='numpy',
                                    attention_backend='cpu')
                actual = Decoder(assets, provider, [args.layer], gdn_backend='numpy',
                                 attention_backend='device')
                for position in range(args.tokens):
                    token = ids[position % len(ids)]
                    expected = reference.step_hidden(token)
                    out = actual.step_hidden(token)
                    m = metrics(out, expected)
                    m.update(position=position, token=token,
                             route_ids_equal=reference.last_routes[args.layer][0] == actual.last_routes[args.layer][0],
                             route_weights_equal=reference.last_routes[args.layer][1] == actual.last_routes[args.layer][1])
                    m['pass'] = m['relative_l2'] < 0.05
                    report['checks'].append(m)
                    print(json.dumps(m), flush=True)
            finally:
                for model in (locals().get('reference'), locals().get('actual')):
                    if model:
                        model.close()
                provider.close()
        report['status'] = 'PASS' if all(c['pass'] for c in report['checks']) else 'FAIL'
    except BaseException as exc:
        report['status'] = 'ERROR'
        report['error'] = str(exc)
        raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
