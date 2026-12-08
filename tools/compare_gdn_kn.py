# Created by hanjunyi
"""Same-FPGA exactness of K-narrow staged C vs ordinary staged C.

This compares the whole first decoder layer and persistent GDN state on the
same board session. It is not a CPU-reference accuracy test.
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

ROOT = Path(__file__).resolve().parents[1]


def delta(after, before):
    return {key: after[key] - before.get(key, 0)
            for key in ('dma_calls', 'dma_bytes', 'dma_s', 'mvm_s', 'mvms')}


def run_arm(board, provider, assets, backend, tokens):
    model = None
    try:
        model = Decoder(assets, provider, [0], gdn_backend=backend, moe_backend='batch')
        records = []
        for token in tokens:
            first = int(board.lib.q36_launches(board.handle))
            stats = board.stats.copy()
            hidden = model.step_hidden(token).copy()
            state = model.mixers[0].state.copy()
            records.append({'hidden': hidden, 'state': state,
                            'launches': int(board.lib.q36_launches(board.handle)) - first,
                            'stats': delta(board.stats, stats)})
        return records
    finally:
        if model:
            model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--tokens', type=int, default=8)
    parser.add_argument('--witness', action='store_true', help='Explicit warm padding readback audit')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= args.tokens <= 128:
        raise ValueError('Token count must be1..128')
    bind_cpu()
    assets = Assets()
    tokens = [108386, 3837, 3709, 109266, 6115, 103724, 95974, 96359]
    tokens = [tokens[i % len(tokens)] for i in range(args.tokens)]
    report = {'created_by': 'hanjunyi', 'scope': 'same-FPGA c-full-stage vs c-k-narrow exactness',
              'status': 'RUNNING', 'warm_witness_enabled': args.witness, 'checks': []}
    provider = None
    try:
        with FPGA(wait_seconds=20) as board:
            board.set_kn_witness(args.witness)
            provider = FPGALinear(assets, board, slots=24)
            expected = run_arm(board, provider, assets, 'c-full-stage', tokens)
            board_stats_before = board.stats.copy()
            actual = run_arm(board, provider, assets, 'c-k-narrow', tokens)
            kn_stats = board.kn_stats()
            provider.close()
            provider = None
        for position, (left, right) in enumerate(zip(expected, actual)):
            exact = bool(np.array_equal(left['hidden'], right['hidden']) and
                         np.array_equal(left['state'], right['state']))
            check = {'position': position, 'hidden_exact': bool(np.array_equal(left['hidden'], right['hidden'])),
                     'state_exact': bool(np.array_equal(left['state'], right['state'])),
                     'launches_equal': left['launches'] == right['launches'],
                     'staged_stats': left['stats'], 'kn_stats': right['stats'], 'pass': exact}
            report['checks'].append(check)
            print(json.dumps(check), flush=True)
        report.update(status='PASS' if all(c['pass'] and c['launches_equal'] for c in report['checks']) else 'FAIL',
                      kn_stats=kn_stats, board_stats_delta=delta(board.stats, board_stats_before))
        print(json.dumps({k: report[k] for k in ('status', 'kn_stats', 'board_stats_delta')}), flush=True)
    except BaseException as exc:
        report['status'] = 'ERROR'
        report['error'] = str(exc)
        raise
    finally:
        if provider:
            provider.close()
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
