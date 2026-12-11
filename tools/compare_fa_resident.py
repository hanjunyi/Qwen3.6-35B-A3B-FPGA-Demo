# Created by hanjunyi
"""Same-board A/B of the 30b-style resident full-attention chain.

Micro: CPU FullAttention + NPU o_proj reference vs the fused native entry
(q36_fa_full 10 steps + q36_fa_gate 3 steps + o_proj MVM, one readback).
Dialog: two generate.py arms with/without --fa-resident, comparing IDs/text,
throughput, DMA calls and launches. Shared lock finite wait, no kill.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.linear import FPGALinear
from runtime.fa import DeviceFullAttention
from runtime.fa_resident import FAResident, verify_fa_gate_manifest
from runtime.cpu_math import FullAttention
from runtime.fpga_lock import FPGAInUseError
from tools.test_fpga_mvm import metrics

ROOT = Path(__file__).resolve().parents[1]
PROMPT = '你好，请用一句话介绍自己。'


def micro():
    verify_fa_gate_manifest()
    report = {'created_by': 'hanjunyi', 'scope': 'resident FA chain vs CPU reference',
              'micro': [], 'status': 'RUNNING'}
    q_gate = np.random.default_rng(37).uniform(-.3, .3, 8192).astype(np.float32)
    seq_rng = np.random.default_rng(41)
    seq = [(seq_rng.uniform(-.3, .3, 512).astype(np.float32),
            seq_rng.uniform(-.3, .3, 512).astype(np.float32)) for _ in range(4)]
    qn = np.ones(256, np.float32)
    # Fresh FPGA session per arm: both arms see identical clean KV cache state.
    outputs = []
    for arm in ('host', 'resident'):
        with FPGA(wait_seconds=20) as board:
            assets = Assets()
            provider = FPGALinear(assets, board, slots=24)
            resident = FAResident(board) if arm == 'resident' else None
            npu = DeviceFullAttention(provider, 3, qn, qn, 8, fa_resident=resident)
            arm_out = []
            try:
                for k, v in seq:
                    if arm == 'resident':
                        arm_out.append(npu.step(q_gate, k, v))
                    else:
                        ctx = npu.step(q_gate, k, v)
                        arm_out.append(provider('block03.self_attn.o_proj', ctx, 4096, 2048))
            finally:
                provider.close()
        outputs.append(arm_out)
    for step, (expected, actual) in enumerate(zip(*outputs)):
        check = {'step': step, **metrics(actual, expected)}
        report['micro'].append(check)
        print(json.dumps(check), flush=True)
    report['micro_pass'] = all(c['finite'] and c['relative_l2'] < .02 for c in report['micro'])
    return report


def dialog(output):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', QWEN3_LN_CPU_LAYERS='30')
    arms = {}
    for arm, extra in (('host', ['--no-fa-resident']), ('resident', ['--fa-resident'])):
        run_dir = output / arm
        command = [sys.executable, '-I', str(ROOT / 'tools/generate.py'),
                   '--no-mtp', '--backend', 'fpga', '--moe-backend', 'batch',
                   '--moe-prefill-groups', '--expert-slots', '86',
                   '--fpga-wait-seconds', '120', '--prompt', PROMPT,
                   '--max-new-tokens', '64', *extra, '--output', str(run_dir)]
        with (output / (arm + '.log')).open('w') as log:
            proc = subprocess.run(command, cwd=str(ROOT), env=env, stdout=log,
                                  stderr=subprocess.STDOUT)
        entry = {'exitcode': proc.returncode}
        if proc.returncode == 0:
            r = json.loads((run_dir / 'run.json').read_text())
            b = r.get('board_stats', {})
            entry.update(status=r.get('status'), generated_ids=r.get('generated_ids'),
                         text=r.get('text'), decode_tps=r.get('decode_tokens_per_s'),
                         prefill_tps=r.get('prefill_tokens_per_s'),
                         dma_calls=b.get('dma_calls'), dma_bytes=b.get('dma_bytes'),
                         dma_s=b.get('dma_s'), native_graph_calls=b.get('native_graph_calls'))
        arms[arm] = entry
        print(arm, json.dumps({k: v for k, v in entry.items()
                              if k not in ('generated_ids', 'text')}), flush=True)
    return arms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--skip-dialog', action='store_true')
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    report = micro()
    if not args.skip_dialog:
        report['dialog'] = dialog(output)
        a, b = report['dialog']['host'], report['dialog']['resident']
        report['ids_equal'] = a.get('generated_ids') == b.get('generated_ids')
        report['text_equal'] = a.get('text') == b.get('text')
    report['status'] = 'PASS' if report['micro_pass'] and (args.skip_dialog or
                        (report['ids_equal'] and report['text_equal'])) else 'FAIL'
    (output / 'SUMMARY.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'micro_pass': report['micro_pass']}, indent=2), flush=True)
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
