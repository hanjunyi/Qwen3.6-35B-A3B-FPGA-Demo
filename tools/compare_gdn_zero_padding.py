# Created by hanjunyi
"""Same-FPGA A/B for session zero padding + narrow feature-port transfers.

Portable analogue of engineering5's cold-position positive-zero padding and
A/B N32 first-consumer narrow read, without AUX descriptors, R139 patches or
fixed T64 inputs. Both arms use the same generated headers and backend; only
the native padding/narrow switch is toggled. Hidden/state exactness and launch
parity are required, DMA/CSR deltas are reported, no threshold is relaxed.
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


def delta(after, before):
    return {key: after[key] - before.get(key, 0)
            for key in ('dma_calls', 'dma_bytes', 'dma_s', 'mvm_s', 'mvms')}


def run_arm(board, provider, assets, tokens, narrow, backend):
    board.set_zero_narrow(narrow)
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
    parser.add_argument('--backend', choices=['c-k-narrow', 'c-full-stage'], default='c-k-narrow')
    parser.add_argument('--wait-seconds', type=float, default=20)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= args.tokens <= 128:
        raise ValueError('Token count must be1..128')
    bind_cpu()
    assets = Assets()
    seeds = [108386, 3837, 3709, 109266, 6115, 103724, 95974, 96359]
    tokens = [seeds[i % len(seeds)] for i in range(args.tokens)]
    report = {'created_by': 'hanjunyi',
              'scope': 'same-FPGA session zero padding/narrow ports vs original 32-port form',
              'backend': args.backend, 'status': 'RUNNING', 'checks': []}
    provider = None
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            provider = FPGALinear(assets, board, slots=24)
            original = run_arm(board, provider, assets, tokens, False, args.backend)
            original_stats = delta(board.stats, {})
            board_stats_before = board.stats.copy()
            narrow = run_arm(board, provider, assets, tokens, True, args.backend)
            zero_stats = board.zero_padding_stats()
            provider.close()
            provider = None
        for position, (left, right) in enumerate(zip(original, narrow)):
            check = {'position': position,
                     'hidden_exact': bool(np.array_equal(left['hidden'], right['hidden'])),
                     'state_exact': bool(np.array_equal(left['state'], right['state'])),
                     'launches_equal': left['launches'] == right['launches'],
                     'original_stats': left['stats'], 'narrow_stats': right['stats']}
            check['pass'] = check['hidden_exact'] and check['state_exact'] and check['launches_equal']
            report['checks'].append(check)
            print(json.dumps(check), flush=True)
        report.update(status='PASS' if all(c['pass'] for c in report['checks']) else 'FAIL',
                      zero_padding=zero_stats, original_total_stats=original_stats,
                      narrow_total_stats=delta(board.stats, board_stats_before))
        print(json.dumps({k: report[k] for k in ('status', 'zero_padding')}), flush=True)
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
