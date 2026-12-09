# Created by hanjunyi
"""Compare one32-head F2W conversion against the safe split-head conversion.

Uses the same input state, one FPGA lock and finite wait. This isolates the
dynamic-weight layout before any MVM; it is not model accuracy validation.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.fpga import FPGA
from runtime.fpga_lock import FPGAInUseError
from runtime.layout import pack_feature
from runtime.host_policy import bind_cpu

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    bind_cpu()
    rng = np.random.default_rng(51)
    state = rng.normal(0, .1, (4096, 128)).astype(np.float16).astype(np.float32)
    report = {'created_by': 'hanjunyi', 'scope': 'F2W layout byte comparison only',
              'status': 'RUNNING'}
    try:
        with FPGA(wait_seconds=20) as board:
            input_addr = 0x0e700000
            output_addr = 0x0ef00000
            board.upload(pack_feature(state), input_addr)
            snapshots = {}
            for split in (0, 1):
                if split == 1:
                    board.upload(np.zeros((32, 32768), dtype=np.uint8), output_addr)
                board._record_native(lambda: board.lib.q36_km_f2w_probe(
                    board.handle, board.io_handle, input_addr, output_addr, split))
                snapshots[split] = board.read_ports(output_addr, 32768, np.uint8).copy()
            equal = bool(np.array_equal(snapshots[0], snapshots[1]))
            diff = np.flatnonzero(snapshots[0].ravel() != snapshots[1].ravel())
            report.update(status='PASS' if equal else 'FAIL', bytes_equal=equal,
                          different_bytes=int(diff.size),
                          first_difference=int(diff[0]) if diff.size else None,
                          max_abs_byte_diff=int(np.max(np.abs(snapshots[0].astype(np.int16)-snapshots[1].astype(np.int16)))))
            print(json.dumps({k: report[k] for k in ('status', 'bytes_equal', 'different_bytes',
                                                     'first_difference', 'max_abs_byte_diff')}), flush=True)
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
