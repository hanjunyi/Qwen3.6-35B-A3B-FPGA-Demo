# Created by hanjunyi
"""Same-board paired A/B of expert cache policies and horizons.

Runs the same generate.py command with a few --cache-policy/--cache-horizon
settings and records expert misses, upload bytes, prefill/decode TPS and
generated IDs/text. Diagnostic only: shared lock finite wait, no kill, no
default change, no threshold relaxation.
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
ARMS = [
    ('decay_lfu_h16', ['--cache-policy', 'decay_lfu', '--cache-horizon', '16']),
    ('lru', ['--cache-policy', 'lru']),
    ('lfu', ['--cache-policy', 'lfu']),
    ('window_lfu_h16', ['--cache-policy', 'window_lfu', '--cache-horizon', '16']),
    ('decay_lfu_h8', ['--cache-policy', 'decay_lfu', '--cache-horizon', '8']),
    ('decay_lfu_h32', ['--cache-policy', 'decay_lfu', '--cache-horizon', '32']),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--max-new-tokens', type=int, default=64)
    p.add_argument('--fpga-wait-seconds', type=float, default=120)
    p.add_argument('--arms', default='', help='Comma-separated arm names (default: all)')
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               QWEN3_LN_CPU_LAYERS='30')
    arms = [x for x in ARMS if not args.arms or x[0] in args.arms.split(',')]
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'arms': {},
              'scope': 'expert cache policy/horizon vs misses and decode speed'}
    for name, extra in arms:
        run_dir = output / name
        command = [sys.executable, '-I', str(ROOT / 'tools/generate.py'),
                   '--no-mtp', '--backend', 'fpga', '--moe-backend', 'batch',
                   '--moe-prefill-groups', '--expert-slots', '86',
                   '--fpga-wait-seconds', str(args.fpga_wait_seconds),
                   '--prompt', PROMPT, '--max-new-tokens', str(args.max_new_tokens),
                   *extra, '--output', str(run_dir)]
        tick = time.perf_counter()
        with (output / (name + '.log')).open('w') as log:
            proc = subprocess.run(command, cwd=str(ROOT), env=env, stdout=log,
                                  stderr=subprocess.STDOUT)
        text = (output / (name + '.log')).read_text(errors='replace')
        entry = {'exitcode': proc.returncode, 'seconds': time.perf_counter() - tick,
                 'options': extra}
        if proc.returncode == 0:
            r = json.loads((run_dir / 'run.json').read_text())
            c = r.get('expert_cache_stats', {})
            s = r.get('expert_store_stats', {})
            b = r.get('board_stats', {})
            entry.update(status=r.get('status'), generated_ids=r.get('generated_ids'),
                         text=r.get('text'), decode_tps=r.get('decode_tokens_per_s'),
                         prefill_tps=r.get('prefill_tokens_per_s'),
                         expert_misses=c.get('expert_misses'), expert_hits=c.get('expert_hits'),
                         evictions=c.get('evictions'), bypasses=c.get('bypasses'),
                         upload_bytes=c.get('upload_bytes'), dma_groups=c.get('dma_groups'),
                         store_read_s=s.get('read_s'), dma_s=b.get('dma_s'),
                         dma_calls=b.get('dma_calls'), wall_s=r.get('wall_s'))
        report['arms'][name] = entry
        print(name, json.dumps({k: v for k, v in entry.items()
                               if k not in ('generated_ids', 'text', 'options')}), flush=True)
        if 'FPGA xdma0 is busy' in text or 'already opened by PID' in text:
            report['hardware_busy'] = True
            break
    (output / 'SUMMARY.json').write_text(json.dumps(report, indent=2) + '\n')
    ok = all(a.get('exitcode') == 0 for a in report['arms'].values())
    report['status'] = 'PASS' if ok else 'FAIL'
    (output / 'SUMMARY.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Summary:', output / 'SUMMARY.json', flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
