# Created by hanjunyi
"""Same-board A/B of the NPU ACT/MUL graph vs exact CPU SiLU.

One FPGA/provider, identical expert prefixes and inputs; toggling `provider.act`
switches `_expert_products` between CPU `silu(gate)*up` and the generated
activate+mul graph. Fixed 1% relative-L2 gate (same as the device-sum path),
not a broad model acceptance claim. Shared lock, finite wait, no kill.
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
from runtime.moe_act import MoeAct, verify_moe_act_manifest
from runtime.fpga_lock import FPGAInUseError
from tools.test_fpga_mvm import metrics

IDS = [255, 0, 1, 4, 17, 61, 128, 200]
LAYERS = [0, 1, 10, 39]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    verify_moe_act_manifest()
    rng = np.random.default_rng(25)
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'checks': [],
              'scope': 'CPU SiLU vs generated NPU ACT/MUL graph', 'gate_relative_l2': 0.01}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            provider = FPGALinear(Assets(), board, slots=86)
            try:
                act = MoeAct(board)
                for layer in LAYERS:
                    provider.begin_experts(layer, IDS)
                    prefixes = [f'block{layer:02d}.mlp.experts.{e}' for e in IDS]
                    prefixes += [f'block{layer:02d}.mlp.shared_expert']
                    x = rng.normal(0, .2, 2048).astype(np.float16).astype(np.float32)
                    expected = provider.expert_batch(x, prefixes, True)
                    provider.act = act
                    try:
                        actual = provider.expert_batch(x, prefixes, True)
                    finally:
                        del provider.act
                    check = {'layer': layer, **metrics(actual.ravel(), expected.ravel())}
                    report['checks'].append(check)
                    print(json.dumps(check), flush=True)
                report['act_calls'] = act.calls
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
    passed = all(c['finite'] and c['relative_l2'] < 0.01 for c in report['checks'])
    report['status'] = 'PASS' if passed else 'FAIL'
    report['worst_relative_l2'] = max(c['relative_l2'] for c in report['checks'])
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'worst_relative_l2': report['worst_relative_l2']},
                     indent=2), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
