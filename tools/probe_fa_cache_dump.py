# Created by hanjunyi
"""Board diagnostic for the cumulative KV cache gap (audit item 4).

After each NPU attention step, dump the (head,position) rows of the generated
cache storages using the dlavm kvcache lowering layout and compare with the
CPU mixer's K/V. This localizes whether the step1 gap comes from cache writes,
the MVM weight read, or softmax. Shared lock, finite wait, no kill.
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
from runtime.fa import DeviceFullAttention
from runtime.cpu_math import FullAttention, rms_norm, partial_rope
from runtime.cpp_math import PTR
from runtime.fpga_lock import FPGAInUseError


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--layer', type=int, default=3)
    p.add_argument('--steps', type=int, default=3)
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    rng = np.random.default_rng(29)
    q_gate = rng.uniform(-.3, .3, 8192).astype(np.float32)
    seq = [(rng.uniform(-.3, .3, 512).astype(np.float32),
            rng.uniform(-.3, .3, 512).astype(np.float32)) for _ in range(args.steps)]
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'layer': args.layer, 'checks': []}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            board.lib.q36_fa_cache_dump.argtypes = [C.c_void_p, C.c_void_p, C.c_int,
                                                     C.c_int, C.c_int, C.c_int, PTR]
            board.lib.q36_fa_cache_dump.restype = C.c_int
            provider = FPGALinear(Assets(), board, slots=24)
            try:
                qn = np.ones(256, dtype=np.float32)
                kn_gain = np.ones(256, dtype=np.float32)
                cpu = FullAttention(qn, kn_gain, max_tokens=args.steps + 1)
                npu = DeviceFullAttention(provider, args.layer, qn, kn_gain, args.steps + 1)
                for step, (k, v) in enumerate(seq):
                    expected = cpu.step(q_gate, k, v)
                    actual = npu.step(q_gate, k, v)
                    kk = partial_rope(rms_norm(np.asarray(k, dtype=np.float32).reshape(2, 256), kn_gain)[None, :, :], step)[0]
                    vv = np.asarray(v, dtype=np.float32).reshape(2, 256)
                    halves = [kk[:, :128], kk[:, 128:], vv[:, :128], vv[:, 128:]]
                    rows = []
                    for slot, half in enumerate(halves):
                        for head in range(2):
                            for pos in range(step + 1):
                                got = np.empty(128, dtype=np.float32)
                                board._record_native(lambda s=slot, h=head, t=pos, o=got:
                                    board.lib.q36_fa_cache_dump(board.handle, board.io_handle,
                                                                args.layer, s, h, t,
                                                                o.ctypes.data_as(PTR)))
                                want = half[head] if pos == step else None
                                rows.append({'slot': slot, 'head': head, 'position': pos,
                                             'max_abs_vs_current': (float(np.abs(got - want).max())
                                                                    if want is not None else None),
                                             'norm': float(np.linalg.norm(got))})
                    check = {'step': step,
                             'context_relative_l2': float(np.linalg.norm(actual - expected) / np.linalg.norm(expected)),
                             'cache_rows': rows}
                    report['checks'].append(check)
                    print(json.dumps({'step': step, 'context_relative_l2': check['context_relative_l2'],
                                      'rows': rows}), flush=True)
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
    output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
