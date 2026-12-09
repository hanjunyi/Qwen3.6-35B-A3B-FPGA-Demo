# Created by hanjunyi
"""Run generate.py dialogs for start-guard modes and report decode/prefill speed.

This is a thin verification wrapper: it does not change the validated default
(fixed/100us). The flush arm is diagnostic_only, never a production promotion.
Each arm takes the shared FPGA lock with a finite wait; busy or unavailable
hardware stops the run without retries, process kills or node changes.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODES = ('fixed', 'flush')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--prompt', default='你好，请用一句话介绍自己。')
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--gdn-backend', default='c-k-narrow')
    parser.add_argument('--slots', type=int, default=86)
    parser.add_argument('--wait-seconds', type=float, default=120)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    parser.add_argument('--fast-start', action='store_true',
                        help='Use --gdn-fast-start instead of --start-guard-mode flush')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= args.max_new_tokens <= 256:
        raise ValueError('max-new-tokens must be1..256')
    output.mkdir(parents=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    report = {'created_by': 'hanjunyi',
              'scope': 'generate.py dialog speed + exactness for start-guard modes',
              'default_guard_us': 100, 'diagnostic_only': True,
              'production_promoted': False, 'fast_start_flag': args.fast_start,
              'status': 'RUNNING', 'arms': []}
    try:
        for mode in args.modes:
            run_dir = output / mode
            command = [sys.executable, '-I', str(ROOT / 'tools/generate.py'),
                       '--no-mtp', '--backend', 'fpga', '--gdn-backend', args.gdn_backend,
                       '--moe-backend', 'batch', '--moe-prefill-groups',
                       '--expert-slots', str(args.slots),
                       '--fpga-wait-seconds', str(args.wait_seconds),
                       '--prompt', args.prompt,
                       '--max-new-tokens', str(args.max_new_tokens),
                       '--output', str(run_dir)]
            if mode != 'fixed':
                command += (['--gdn-fast-start'] if args.fast_start
                            else ['--start-guard-mode', mode])
            started = time.perf_counter()
            with (output / f'{mode}.log').open('w') as log:
                proc = subprocess.run(command, cwd=str(ROOT), env=env,
                                      stdout=log, stderr=subprocess.STDOUT)
            log_text = (output / f'{mode}.log').read_text(errors='replace')
            entry = {'mode': mode, 'exitcode': proc.returncode,
                     'seconds': time.perf_counter() - started}
            if proc.returncode == 0:
                data = json.loads((run_dir / 'run.json').read_text())
                o = data.get('optimization', {})
                entry.update(status=data.get('status'),
                             text=data.get('text'), generated_ids=data.get('generated_ids'),
                             prefill_tps=data.get('prefill_tokens_per_s'),
                             decode_tps=data.get('decode_tokens_per_s'),
                             prefill_s=data.get('prefill_s'), decode_s=data.get('decode_s'),
                             wall_s=data.get('wall_s'),
                             start_guard_us=o.get('start_guard_us'),
                             start_guard_mode=o.get('start_guard_mode'),
                             control_device=o.get('control_device'),
                             mvm_s=data.get('board_stats', {}).get('mvm_s'),
                             dma_calls=data.get('board_stats', {}).get('dma_calls'),
                             dma_bytes=data.get('board_stats', {}).get('dma_bytes'),
                             launches=data.get('gdn_kn', {}).get('launches'),
                             zero_padding=data.get('zero_padding'),
                             csr_burst=data.get('gdn_kn', {}).get('csr_burst'))
                print(f"MODE {mode}: {entry['status']} prefill={entry['prefill_tps']:.3f} TPS, "
                      f"decode={entry['decode_tps']:.3f} TPS, wall={entry['wall_s']:.3f}s, "
                      f"mvm_s={entry['mvm_s']:.3f}s", flush=True)
            else:
                print(f'MODE {mode}: exit={proc.returncode}', flush=True)
            report['arms'].append(entry)
            if any(word in log_text for word in ('FPGA xdma0 is busy', 'already opened by PID',
                                                 'is unavailable; the driver node layout changed')):
                report['hardware_unavailable'] = True
                report['board_steps_stopped'] = 'No further board jobs; no retries or kills'
                break
        good = [a for a in report['arms'] if a['exitcode'] == 0 and a.get('status') == 'COMPLETED']
        if len(good) >= 2:
            report['ids_exact'] = all(a['generated_ids'] == good[0]['generated_ids'] for a in good)
            report['text_exact'] = all(a['text'] == good[0]['text'] for a in good)
            report['launches_equal'] = len({a['launches'] for a in good}) == 1
            report['dma_equal'] = (len({a['dma_calls'] for a in good}) == 1 and
                                   len({a['dma_bytes'] for a in good}) == 1)
            report['decode_ratio'] = good[1]['decode_tps'] / good[0]['decode_tps']
            print(f"VERDICT ids_exact={report['ids_exact']} text_exact={report['text_exact']} "
                  f"launches_equal={report['launches_equal']} dma_equal={report['dma_equal']} "
                  f"decode_ratio={report['decode_ratio']:.3f}x", flush=True)
        report['status'] = ('HARDWARE_UNAVAILABLE' if report.get('hardware_unavailable')
                            else 'PASS' if good and len(good) == len(args.modes)
                            and all(k in report and report[k] for k in
                                    ('ids_exact', 'text_exact', 'launches_equal', 'dma_equal'))
                            else 'FAIL')
    except BaseException as exc:
        report['status'] = 'ERROR'
        report['error'] = str(exc)
        raise
    finally:
        (output / 'SUMMARY.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
        print('Summary:', output / 'SUMMARY.json', flush=True)
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
