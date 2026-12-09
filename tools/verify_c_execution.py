# Created by hanjunyi
"""Same-FPGA C execution contracts: grouped/serial, reset and repeated generation.

This is NOT a CPU-reference accuracy test. It checks identical C arithmetic
under different prefill organization and session lifecycle. Real input accuracy
is reported separately by compare_c1_layer.py, with unchanged tolerances.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--backend', choices=['c-hybrid', 'c-full', 'c-hybrid-stage', 'c-full-stage', 'c-k-narrow', 'c-k-multihead'], default='c-full')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    bind_cpu()
    assets = Assets()
    ids = [108386, 3837]
    layers = [0, 1, 2, 3]
    report = {'created_by': 'hanjunyi', 'backend': args.backend,
              'scope': 'Same-device grouped/serial and reset behavior only; not reference accuracy',
              'status': 'RUNNING'}
    model = None
    provider = None
    try:
        with FPGA(wait_seconds=20) as board:
            provider = FPGALinear(assets, board, slots=24)
            model = Decoder(assets, provider, layers, gdn_backend=args.backend)
            for token in ids:
                serial = model.step_hidden(token)
            serial_states = {l: model.mixers[l].state.copy() for l in layers[:3]}
            serial_follow = model.step_hidden(3709).copy()
            model.reset()
            grouped = model.prefill(ids)
            grouped_states = {l: model.mixers[l].state.copy() for l in layers[:3]}
            grouped_follow = model.step_hidden(3709).copy()
            report['prefill_hidden_exact'] = bool(np.array_equal(serial, grouped))
            report['prefill_states_exact'] = bool(all(np.array_equal(serial_states[l], grouped_states[l])
                                                     for l in layers[:3]))
            report['follow_decode_exact'] = bool(np.array_equal(serial_follow, grouped_follow))
            model.reset()
            model.step_hidden(ids[0])
            for l in layers[:3]:
                if not np.isfinite(model.mixers[l].state).all():
                    raise ValueError('Nonfinite state after reset')
            report['state_finite_after_reset'] = True
            report['bank_ring_position_after_restart'] = {
                str(l): {'position': model.mixers[l].position,
                         'bank': model.mixers[l].bank, 'ring': model.mixers[l].ring}
                for l in layers[:3]
            }
            report['status'] = 'PASS' if all(report[key] for key in (
                'prefill_hidden_exact', 'prefill_states_exact', 'follow_decode_exact',
                'state_finite_after_reset')) else 'FAIL'
            model.close()
            provider.close()
            model = provider = None
    except BaseException as exc:
        report['status'] = 'ERROR'
        report['error'] = str(exc)
        raise
    finally:
        if model:
            model.close()
        if provider:
            provider.close()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
