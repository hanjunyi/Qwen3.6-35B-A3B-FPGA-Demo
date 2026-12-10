# Created by hanjunyi
"""Reproducible diagnostic for the 30b-style per-slot attention graphs.

Uses q36_fa_slot_io (static per-slot cache address plans) on identical varying
synthetic inputs and compares with CPU FullAttention. The production path stays
q36_fa_full_bind. Shared lock, finite wait, no kill, no default change.
"""
import argparse
import ctypes as C
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.linear import FPGALinear
from runtime.cpu_math import FullAttention, rms_norm, partial_rope, sigmoid
from runtime.cpp_math import PTR
from runtime.fpga_lock import FPGAInUseError
from tools.test_fpga_mvm import metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--steps', type=int, default=4)
    p.add_argument('--slot', type=int, default=0)
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= args.steps <= 32 or not 0 <= args.slot < 10:
        raise ValueError('Invalid step count or slot')
    rng = np.random.default_rng(7)
    q_gate = rng.uniform(-.3, .3, 8192).astype(np.float32)
    seq = [(rng.uniform(-.3, .3, 512).astype(np.float32),
            rng.uniform(-.3, .3, 512).astype(np.float32)) for _ in range(args.steps)]
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'slot': args.slot,
              'scope': 'CPU FullAttention vs 30b-style per-slot generated graph',
              'checks': []}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            board.lib.q36_fa_slot_io.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int,
                                                  C.c_int] + [PTR] * 8
            board.lib.q36_fa_slot_io.restype = C.c_int
            provider = FPGALinear(Assets(), board, slots=24)
            try:
                qn = np.ones(256, dtype=np.float32)
                cpu = FullAttention(qn, qn, max_tokens=args.steps + 1)
                for step, (k, v) in enumerate(seq):
                    expected = cpu.step(q_gate, k, v)
                    qg = q_gate.reshape(16, 512)
                    q = partial_rope(rms_norm(qg[:, :256], qn), step)
                    kk = partial_rope(rms_norm(np.asarray(k).reshape(2, 256), qn), step)
                    vv = np.asarray(v, dtype=np.float32).reshape(2, 256)
                    parts = [q[:, :128], q[:, 128:], kk[:, :128], kk[:, 128:],
                             vv[:, :128], vv[:, 128:]]
                    ptr = [np.ascontiguousarray(x.ravel()).ctypes.data_as(PTR) for x in parts]
                    out0 = np.empty(2048, dtype=np.float32)
                    out1 = np.empty(2048, dtype=np.float32)
                    board._record_native(lambda s=step, a=out0, b=out1:
                        board.lib.q36_fa_slot_io(board.handle, board.io_handle, args.slot,
                                                 1, s, ptr[0], ptr[2], ptr[1], ptr[3],
                                                 ptr[4], ptr[5], a.ctypes.data_as(PTR),
                                                 b.ctypes.data_as(PTR)))
                    gate = qg[:, 256:]
                    actual = np.concatenate((out0.reshape(16, 128) * sigmoid(gate[:, :128]),
                                             out1.reshape(16, 128) * sigmoid(gate[:, 128:])),
                                            axis=1).ravel()
                    check = {'step': step, **metrics(actual, expected)}
                    report['checks'].append(check)
                    print(json.dumps(check), flush=True)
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
    report['status'] = 'DIAGNOSTIC'
    report['proven'] = all(c['relative_l2'] < .02 for c in report['checks'])
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'proven': report['proven']}, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
