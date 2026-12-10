# Created by hanjunyi
"""Step-level localization of the cumulative KV gap (audit item 4).

After a normal step0 through q36_fa_io, upload step1 inputs and run generated
steps 1..10 individually with q36_fa_probe; compare scores, probabilities and
AV outputs with the CPU FullAttention reference. Diagnostic only: shared lock
finite wait, no kill, no default change.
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
from runtime.cpu_math import FullAttention, rms_norm, partial_rope, sigmoid
from runtime.cpp_math import PTR
from runtime.fpga_lock import FPGAInUseError
from tools.test_fpga_mvm import metrics

SCRATCH = 0x0fa20000
STRIDE = 0x20000


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--layer', type=int, default=3)
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    rng = np.random.default_rng(37)
    q_gate = rng.uniform(-.3, .3, 8192).astype(np.float32)
    seq = [(rng.uniform(-.3, .3, 512).astype(np.float32),
            rng.uniform(-.3, .3, 512).astype(np.float32)) for _ in range(2)]
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'layer': args.layer, 'checks': []}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            board.lib.q36_fa_probe.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int,
                                               C.c_int, C.c_int, C.c_uint64, C.c_int, PTR]
            board.lib.q36_fa_probe.restype = C.c_int
            board.lib.q36_fa_probe_upload.argtypes = [C.c_void_p, C.c_void_p] + [PTR] * 6
            board.lib.q36_fa_probe_upload.restype = C.c_int
            provider = FPGALinear(Assets(), board, slots=24)
            try:
                qn = np.ones(256, dtype=np.float32)
                npu = DeviceFullAttention(provider, args.layer, qn, qn, 8)
                cpu = FullAttention(qn, qn, max_tokens=8)
                # Step0 establishes the cache with the first (k,v).
                cpu.step(q_gate, *seq[0])
                npu.step(q_gate, *seq[0])
                # Step1: split inputs like DeviceFullAttention.step.
                qg = q_gate.reshape(16, 512)
                q = partial_rope(rms_norm(qg[:, :256], qn), 1)
                kk = partial_rope(rms_norm(np.asarray(seq[1][0]).reshape(2, 256), qn), 1)
                vv = np.asarray(seq[1][1], dtype=np.float32).reshape(2, 256)
                parts = [q[:, :128], q[:, 128:], kk[:, :128], kk[:, 128:],
                         vv[:, :128], vv[:, 128:]]
                ptr = [np.ascontiguousarray(x.ravel()).ctypes.data_as(PTR) for x in parts]
                board._record_native(lambda: board.lib.q36_fa_probe_upload(
                    board.handle, board.io_handle, ptr[0], ptr[2], ptr[1], ptr[3], ptr[4], ptr[5]))
                # Expected CPU scores/probs/context for step1.
                keys = np.repeat(cpu.keys[:2], 8, axis=1)
                values = np.repeat(cpu.values[:2], 8, axis=1)
                scores = np.einsum('hd,thd->ht', q, keys) / np.float32(16)
                probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
                probs /= probs.sum(axis=-1, keepdims=True)
                context = (np.einsum('ht,thd->hd', probs, values) *
                           sigmoid(qg[:, 256:])).reshape(4096)
                padded_scores = np.zeros((16, 32), dtype=np.float32)
                padded_scores[:, :2] = scores
                padded_probs = np.zeros((16, 32), dtype=np.float32)
                padded_probs[:, :2] = probs
                reads = [(2, SCRATCH + 0 * STRIDE, 512, 'scores_half0'),
                         (4, SCRATCH + 1 * STRIDE, 512, 'scores_half1'),
                         (5, SCRATCH + 2 * STRIDE, 512, 'scores_add'),
                         (6, SCRATCH + 0 * STRIDE, 512, 'probs'),
                         (8, SCRATCH + 3 * STRIDE, 2048, 'context0'),
                         (10, SCRATCH + 4 * STRIDE, 2048, 'context1')]
                for step, addr, channels, label in reads:
                    got = np.empty(channels, dtype=np.float32)
                    board._record_native(lambda s=step, a=addr, c=channels, o=got:
                        board.lib.q36_fa_probe(board.handle, board.io_handle, args.layer,
                                               s, 1, 1, a, c, o.ctypes.data_as(PTR)))
                    if label in ('scores_half0', 'scores_half1', 'scores_add'):
                        want = (padded_scores if label == 'scores_add' else padded_scores / 2).ravel()
                    elif label == 'probs':
                        want = padded_probs.ravel()
                    else:
                        want = context[:2048] if label == 'context0' else context[2048:]
                    check = {'step': step, 'label': label, **metrics(got, want)}
                    report['checks'].append(check)
                    print(json.dumps(check), flush=True)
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
