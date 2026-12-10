# Created by hanjunyi
"""Same-board A/B of a per-layer expert slot pool plan.

Two generate.py arms with identical options; the pool arm uses
--expert-cache-pool with the same total HBM budget. Compares IDs/text,
expert misses/evictions/upload bytes, prefill/decode TPS and DMA counters.
Shared lock finite wait, no kill, no default change.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROMPT = '你好，请用一句话介绍自己。'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--plan', required=True)
    p.add_argument('--max-new-tokens', type=int, default=64)
    p.add_argument('--fpga-wait-seconds', type=float, default=120)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               QWEN3_LN_CPU_LAYERS='30')
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'arms': {},
              'plan': args.plan, 'scope': 'uniform slots vs per-layer pool plan'}
    for arm, extra in (('uniform', []), ('pool', ['--expert-cache-pool', args.plan])):
        run_dir = output / arm
        command = [sys.executable, '-I', str(ROOT / 'tools/generate.py'),
                   '--no-mtp', '--backend', 'fpga', '--moe-backend', 'batch',
                   '--moe-prefill-groups', '--expert-slots', '86',
                   '--fpga-wait-seconds', str(args.fpga_wait_seconds),
                   '--prompt', PROMPT, '--max-new-tokens', str(args.max_new_tokens),
                   *extra, '--output', str(run_dir)]
        tick = time.perf_counter()
        with (output / (arm + '.log')).open('w') as log:
            proc = subprocess.run(command, cwd=str(ROOT), env=env, stdout=log,
                                  stderr=subprocess.STDOUT)
        text = (output / (arm + '.log')).read_text(errors='replace')
        entry = {'exitcode': proc.returncode, 'seconds': time.perf_counter() - tick,
                 'options': extra}
        if proc.returncode == 0:
            r = json.loads((run_dir / 'run.json').read_text())
            c = r.get('expert_cache_stats', {})
            b = r.get('board_stats', {})
            entry.update(status=r.get('status'), generated_ids=r.get('generated_ids'),
                         text=r.get('text'), decode_tps=r.get('decode_tokens_per_s'),
                         prefill_tps=r.get('prefill_tokens_per_s'),
                         expert_misses=c.get('expert_misses'), expert_hits=c.get('expert_hits'),
                         evictions=c.get('evictions'), upload_bytes=c.get('upload_bytes'),
                         dma_groups=c.get('dma_groups'), dma_s=b.get('dma_s'),
                         dma_calls=b.get('dma_calls'), wall_s=r.get('wall_s'))
        report['arms'][arm] = entry
        print(arm, json.dumps({k: v for k, v in entry.items()
                               if k not in ('generated_ids', 'text', 'options')}), flush=True)
        if 'FPGA xdma0 is busy' in text or 'already opened by PID' in text:
            report['hardware_busy'] = True
            break
    a, b = report['arms'].get('uniform', {}), report['arms'].get('pool', {})
    report['ids_equal'] = a.get('generated_ids') == b.get('generated_ids')
    report['text_equal'] = a.get('text') == b.get('text')
    report['status'] = 'PASS' if (a.get('exitcode') == 0 and b.get('exitcode') == 0
                                  and report['ids_equal'] and report['text_equal']) else 'FAIL'
    (output / 'SUMMARY.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'ids_equal': report['ids_equal'],
                      'misses_uniform': a.get('expert_misses'), 'misses_pool': b.get('expert_misses'),
                      'decode_uniform': a.get('decode_tps'), 'decode_pool': b.get('decode_tps')},
                     indent=2), flush=True)
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
