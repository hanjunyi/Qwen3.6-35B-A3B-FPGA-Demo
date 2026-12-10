# Created by hanjunyi
"""30b QWEN3_EXPERT_CACHE_VERIFY analogue: per-slot HBM cache readback audit.

Loads Top8 experts through the normal cache policy on the same board, then
reads back every occupied slot and compares byte-for-byte with the indexed SSD
records. Diagnostic only: shared lock finite wait, no kill, no default change.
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
from runtime.fpga_lock import FPGAInUseError

IDS = [255, 0, 1, 4, 17, 61, 128, 200]
LAYERS = [0, 1, 10, 39]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--slots', type=int, default=24)
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'slots': args.slots,
              'scope': 'per-slot expert cache readback vs indexed SSD records', 'checks': []}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            provider = FPGALinear(Assets(), board, slots=args.slots)
            try:
                cache = provider.cache
                for layer in LAYERS:
                    cache.load(layer, IDS)
                    tags = cache.policy.resident(layer)
                    slots = {e: s for s, e in enumerate(tags) if e >= 0 and e in IDS}
                    check = cache.verify(layer, slots)
                    check['experts'] = sorted(slots)
                    report['checks'].append(check)
                    print(json.dumps(check), flush=True)
                report['stats'] = cache.stats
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
    passed = (all(c['mismatched_slots'] == 0 and c['checked_slots'] > 0
                  for c in report['checks']) and len(report['checks']) == len(LAYERS))
    report['status'] = 'PASS' if passed else 'FAIL'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'],
                      'verified_slots': sum(c['checked_slots'] for c in report['checks'])},
                     indent=2), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
