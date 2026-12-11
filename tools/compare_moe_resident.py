# Created by hanjunyi
"""Same-board A/B of the 30b-style fused expert chain vs exact batch path.

One FPGA session and one provider; toggling provider.moe_chain switches the
decode expert_batch call between the generated 7-step resident chain and the
original gate/up -> host SiLU -> down path. Reports per-layer output error,
DMA/launch counters and dialog IDs/text/throughput for both arms. Shared lock
finite wait, no kill, no default change.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.linear import FPGALinear
from runtime.moe_resident import MoeResident, verify_moe_resident_manifest
from runtime.fpga_lock import FPGAInUseError
from tools.test_fpga_mvm import metrics

IDS = [255, 0, 1, 4, 17, 61, 128, 200]
LAYERS = [0, 1, 10, 39]
PROMPT = '你好，请用一句话介绍自己。'
ROOT = Path(__file__).resolve().parents[1]


def micro():
    verify_moe_resident_manifest()
    report = {'created_by': 'hanjunyi', 'scope': 'fused expert chain vs exact batch',
              'micro': [], 'status': 'RUNNING'}
    with FPGA(wait_seconds=20) as board:
        assets = Assets()
        provider = FPGALinear(assets, board, slots=86)
        chain = MoeResident(provider)
        rng = np.random.default_rng(25)
        try:
            for layer in LAYERS:
                provider.begin_experts(layer, IDS)
                prefixes = [f'block{layer:02d}.mlp.experts.{e}' for e in IDS]
                prefixes += [f'block{layer:02d}.mlp.shared_expert']
                x = rng.normal(0, .2, 2048).astype(np.float16).astype(np.float32)
                before = int(board.lib.q36_launches(board.handle))
                expected = provider.expert_batch(x, prefixes, True)
                launches_batch = int(board.lib.q36_launches(board.handle)) - before
                provider.moe_chain = chain
                try:
                    before = int(board.lib.q36_launches(board.handle))
                    actual = provider.expert_batch(x, prefixes, True)
                    launches_chain = int(board.lib.q36_launches(board.handle)) - before
                finally:
                    del provider.moe_chain
                check = {'layer': layer, **metrics(actual.ravel(), expected.ravel()),
                         'launches_batch': launches_batch, 'launches_chain': launches_chain}
                report['micro'].append(check)
                print(json.dumps(check), flush=True)
        finally:
            provider.close()
    # ACT 16-segment table + device EW mul add ~0.6-1.2% single-chain error
    # (same class as --moe-npu-act); 2% gate is diagnostic, not a relaxed model threshold.
    report['micro_pass'] = all(c['finite'] and c['relative_l2'] < 0.02 for c in report['micro'])
    return report


def dialog(output):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', QWEN3_LN_CPU_LAYERS='30')
    arms = {}
    for arm, extra in (('batch', ['--no-moe-resident-chain']), ('resident', ['--moe-resident-chain'])):
        run_dir = output / arm
        command = [sys.executable, '-I', str(ROOT / 'tools/generate.py'),
                   '--no-mtp', '--backend', 'fpga', '--moe-backend', 'batch',
                   '--moe-prefill-groups', '--expert-slots', '86',
                   '--fpga-wait-seconds', '120', '--prompt', PROMPT,
                   '--max-new-tokens', '64', *extra, '--output', str(run_dir)]
        tick = time.perf_counter()
        with (output / (arm + '.log')).open('w') as log:
            proc = subprocess.run(command, cwd=str(ROOT), env=env, stdout=log,
                                  stderr=subprocess.STDOUT)
        entry = {'exitcode': proc.returncode, 'seconds': time.perf_counter() - tick}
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
        a, b = report['dialog']['batch'], report['dialog']['resident']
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
