# Created by hanjunyi
"""Same-board A/B of the NPU MoE residual/gate merge graph (audit item 5).

Two Decoders on one FPGA/provider, identical tokens: host sigmoid/mul/add vs
generated q36_moe_merge. Reports per-token hidden metrics, route equality and
next-token IDs. Experimental path only; no threshold relaxation beyond the
documented FP16/ACT tolerance, shared lock finite wait, no kill.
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
from runtime.moe_merge import verify_moe_merge_manifest
from runtime.fpga_lock import FPGAInUseError
from tools.test_fpga_mvm import metrics

TOKENS = [108386, 3837, 3709, 109266, 6115, 103724, 95974, 96359]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--layers', default='0')
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    layers = [int(x) for x in args.layers.split(',')]
    verify_moe_merge_manifest()
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'layers': layers,
              'scope': 'host merge vs generated NPU merge', 'checks': []}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            provider = FPGALinear(Assets(), board, slots=86)
            try:
                host = Decoder(Assets(), provider, layers, moe_backend='batch')
                npu = Decoder(Assets(), provider, layers, moe_backend='batch', moe_merge=True)
                try:
                    for position, token in enumerate(TOKENS):
                        expected = host.step_hidden(token)
                        actual = npu.step_hidden(token)
                        check = {'position': position, 'token': token, **metrics(actual, expected),
                                 'routes_equal': host.last_routes[layers[-1]] == npu.last_routes[layers[-1]],
                                 'host_id': int(host.lm_token(expected)[0])}
                        report['checks'].append(check)
                        print(json.dumps(check), flush=True)
                finally:
                    host.close(); npu.close()
                report['merge_calls'] = npu.merge.calls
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
    passed = all(c['relative_l2'] < .02 and c['routes_equal'] for c in report['checks'])
    report['status'] = 'PASS' if passed else 'FAIL'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'],
                      'worst_relative_l2': max(c['relative_l2'] for c in report['checks'])},
                     indent=2), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
