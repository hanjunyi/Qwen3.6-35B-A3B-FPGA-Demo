# Created by hanjunyi
"""Host-only verification of GDN/KV chronology tickets (engineering5-like
non-AUX chunk-prefill accounting). Uses the CPU backend so it needs no FPGA,
no assets listing and no device lock; never changes model arithmetic.
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.linear import CPULinear
from runtime.model import Decoder
from runtime.ticket_audit import audit_tickets


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--tokens', type=int, default=8)
    p.add_argument('--steps', type=int, default=3)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= args.tokens <= 32 or not 1 <= args.steps <= 16:
        raise ValueError('Invalid token or step count')
    assets = Assets()
    model = Decoder(assets, CPULinear(assets), [0, 1, 2, 3], gdn_backend='numpy')
    try:
        tokens = [108386, 3837, 3709, 109266, 6115, 103724, 95974, 96359]
        ids = [tokens[i % len(tokens)] for i in range(args.tokens)]
        model.prefill(ids)
        for step in range(args.steps):
            model.step_hidden(tokens[step % len(tokens)])
        first = model.ticket_report()
        model.reset()
        model.prefill(ids[:4])
        model.step_hidden(tokens[0])
        second = model.ticket_report()
    finally:
        model.close()
    report = {'created_by': 'hanjunyi', 'scope': 'host GDN/KV generation tickets',
              'first_generation': first, 'after_reset': second,
              'tokens': args.tokens, 'steps': args.steps}
    report['status'] = 'PASS' if (first['chronology_ok'] and second['chronology_ok']
                                  and first['generation'] == 0 and second['generation'] == 1
                                  and first['prefill_tickets'] == 4
                                  and first['decode_tickets'] == 4 * args.steps) else 'FAIL'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
