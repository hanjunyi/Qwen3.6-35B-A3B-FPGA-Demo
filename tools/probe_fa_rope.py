# Created by hanjunyi
"""Board-only diagnostic for the qwen partial-RoPE64 pew plane format.

Uses controlled pew planes (identity cos=1/sin=0, rotation cos=0/sin=1 and a
position-dependent cos ramp) to prove the generated rope_qwen layout: standard
q36_upload_feature channels, 8 occupied pew ports x [MAX_TOKEN,16] FP16,
[cos64|sin64] per position and the CPU rotate_half sign convention. No RTL,
bitstream or system change; shared FPGA lock with finite wait.
"""
import argparse
import ctypes as C
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.fpga import FPGA
from runtime.fa_offload import (FA_OFF_ROPE_INPUT, FA_OFF_ROPE_OUT, FA_PEW,
                                pew_table, verify_fa_offload_manifest)
from runtime.cpp_math import PTR
from runtime.fpga_lock import FPGAInUseError


def run(board, x, position):
    x = np.ascontiguousarray(x, dtype=np.float32)
    out = np.empty(x.size, dtype=np.float32)
    params = (C.c_uint64 * 3)(FA_OFF_ROPE_INPUT, FA_PEW, FA_OFF_ROPE_OUT)
    board._record_native(lambda: board.lib.q36_fa_offload(
        board.handle, board.io_handle, 2, position,
        x.ctypes.data_as(PTR), None, params, out.ctypes.data_as(PTR)))
    return out


def upload(board, values):
    plane = np.ascontiguousarray(values.reshape(2048, 8, 16).transpose(1, 0, 2)
                                 .copy().view(np.uint8).reshape(8, 65536))
    for port in range(8):
        board._dma(port, FA_PEW, data=plane[port])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    verify_fa_offload_manifest()
    x = np.zeros(16 * 128, dtype=np.float32)
    xi = x.reshape(16, 128)
    xi[:, 0] = 1.0
    xi[:, 64] = 2.0
    rotate = np.concatenate((-xi[:, 64:], xi[:, :64]), axis=1).ravel()
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'checks': {}}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            board.lib.q36_fa_offload.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int,
                                                  PTR, PTR, C.POINTER(C.c_uint64), PTR]
            board.lib.q36_fa_offload.restype = C.c_int
            v = np.zeros((2048, 128), dtype=np.float16)
            v[:, :64] = 1
            upload(board, v)
            report['checks']['identity_max_abs'] = float(np.abs(run(board, x, 3) - x).max())
            v[:, :64] = 0
            v[:, 64:] = 1
            upload(board, v)
            rot = run(board, x, 3)
            report['checks']['rotation_plus_max_abs'] = float(np.abs(rot - rotate).max())
            report['checks']['rotation_minus_max_abs'] = float(np.abs(rot + rotate).max())
            v[:, :] = 0
            for t in range(2048):
                v[t, :64] = np.float16(t / 1000.0)
            upload(board, v)
            for pos in (0, 1, 3, 17, 100):
                report['checks'][f'position_ramp_{pos}'] = float(run(board, x, pos).reshape(16, 128)[0, 0])
            analytic = pew_table(1)
            for port in range(8):
                board._dma(port, FA_PEW, data=analytic[port])
            report['checks']['analytic_pos3_first'] = float(run(board, x, 3).reshape(16, 128)[0, 0])
            report['launches'] = board.lib.q36_launches(board.handle)
    except BaseException as exc:
        report['status'] = 'ERROR'
        report['error'] = str(exc)
        raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
    c = report['checks']
    passed = (c['identity_max_abs'] < .01 and c['rotation_plus_max_abs'] < .01
              and c['rotation_minus_max_abs'] > 1.0
              and all(abs(c[f'position_ramp_{pos}'] - pos / 1000.) < .01 for pos in (0, 1, 3, 17, 100)))
    report['status'] = 'PASS' if passed else 'FAIL'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
