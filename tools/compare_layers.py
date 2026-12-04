# Created by hanjunyi
"""Teacher-forced CPU/FPGA scheme-A layer comparisons with declared boundaries."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.linear import CPULinear, FPGALinear
from runtime.model import Decoder
from runtime.fpga import FPGA
from tools.test_fpga_mvm import metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--layers', default='0')
    parser.add_argument('--tokens', default='108386,3837')
    parser.add_argument('--split-inputs', type=int, choices=[0], default=0,
                        help='Input splitting is disabled in the rebuilt backend runtime')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    layers = [int(x) for x in args.layers.split(',')]
    tokens = [int(x) for x in args.tokens.split(',')]
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    from runtime.host_policy import bind_cpu
    bind_cpu()
    assets = Assets()
    cpu = Decoder(assets, CPULinear(assets), layers)
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'layers': layers,
              'tokens': tokens, 'checks': [], 'cpu_affinity': sorted(os.sched_getaffinity(0))}
    start = time.perf_counter()
    try:
        with FPGA() as board:
            provider = FPGALinear(assets, board)
            fpga = Decoder(assets, provider, layers)
            for pos, token in enumerate(tokens):
                reference = {}
                cpu.step_hidden(token, lambda l, x, r: reference.update({l: (x.copy(), r)}))
                def check(layer, hidden, route):
                    expected, expected_route = reference[layer]
                    m = metrics(hidden, expected)
                    m.update({'position': pos, 'token': token, 'layer': layer,
                              'reference_route': expected_route[0], 'actual_route': route[0],
                              'route_set_equal': sorted(expected_route[0]) == sorted(route[0]),
                              'pass': m['cosine'] > .99 and m['relative_l2'] < .1})
                    report['checks'].append(m)
                    output.write_text(json.dumps(report, indent=2) + '\n')
                    print(json.dumps(m), flush=True)
                fpga.step_hidden(token, check)
                for layer in layers:
                    if hasattr(cpu.mixers[layer], 'state'):
                        m = metrics(fpga.mixers[layer].state.flatten(), cpu.mixers[layer].state.flatten())
                        m.update({'position': pos, 'layer': layer, 'object': 'GDN_state'})
                        report['checks'].append(m)
            report['board'] = board.stats
            report['linear'] = provider.stats
            report['status'] = 'PASS' if all(c.get('pass', True) for c in report['checks']) else 'FAIL'
    except BaseException as exc:
        report['status'] = 'ERROR'
        report['error'] = str(exc)
        raise
    finally:
        report['wall_s'] = time.perf_counter() - start
        output.write_text(json.dumps(report, indent=2) + '\n')
    if report['status'] != 'PASS':
        raise SystemExit(1)

if __name__ == '__main__':
    main()
