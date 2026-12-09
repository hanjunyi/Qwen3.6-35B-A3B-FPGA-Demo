# Created by hanjunyi
"""Multi-prompt dialog-level alignment check for the GDN backends.

Runs ordinary generate.py dialogs (not hidden/state A/B) for several prompts and
compares emitted token IDs, text, EOS and prefill/decode speed between the staged
reference (c-full-stage) and the K-narrow aligned backend (c-k-narrow). Supports
AB/BA/ABBA ordering like engineering5 paired runs, but never imports its frozen
AUX/PDI/ELF plan. Each invocation takes the shared FPGA lock with a finite wait;
busy or unavailable hardware stops the run without retries or process kills.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPTS = ['你好，请用一句话介绍自己。', '请解释一下什么是深度学习。', '用一句话说明今天天气。']
ARMS = {'A': 'c-full-stage', 'B': 'c-k-narrow'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--prompts', nargs='+', default=DEFAULT_PROMPTS)
    parser.add_argument('--order', choices=['AB', 'BA', 'ABBA'], default='AB')
    parser.add_argument('--max-new-tokens', type=int, default=16)
    parser.add_argument('--slots', type=int, default=86)
    parser.add_argument('--wait-seconds', type=float, default=20)
    parser.add_argument('--guard', type=int, default=None,
                        help='Optional diagnostic start guard in us for both arms; default keeps100us')
    parser.add_argument('--guard-a', type=int, default=None, help='Diagnostic guard for arm A only')
    parser.add_argument('--guard-b', type=int, default=None, help='Diagnostic guard for arm B only')
    parser.add_argument('--mode-a', choices=['fixed', 'adaptive', 'flush'], default='fixed')
    parser.add_argument('--mode-b', choices=['fixed', 'adaptive', 'flush'], default='fixed')
    parser.add_argument('--same-backend', choices=['c-full-stage', 'c-k-narrow', 'numpy'],
                        default=None, help='Use the same GDN backend for both arms (pure guard A/B)')
    parser.add_argument('--context-ids', default=None,
                        help='Comma-separated token IDs for one fixed long-context dialog case')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= args.max_new_tokens <= 256 or not args.prompts:
        raise ValueError('Invalid prompt/token limits')
    guards = {'A': args.guard_a if args.guard_a is not None else args.guard,
              'B': args.guard_b if args.guard_b is not None else args.guard}
    for value in guards.values():
        if value is not None and not 0 <= value <= 1000:
            raise ValueError('guard must be0..1000us')
    arms = dict(ARMS)
    if args.same_backend:
        arms = {'A': args.same_backend, 'B': args.same_backend}
    if args.context_ids:
        context = [int(x) for x in args.context_ids.split(',')]
        if not 1 <= len(context) <= 2048:
            raise ValueError('context length outside capacity')
        cases = [{'index': 0, 'prompt': None, 'context_ids': args.context_ids,
                  'context_tokens': len(context)}]
    else:
        cases = [{'index': i, 'prompt': prompt, 'context_ids': None, 'context_tokens': None}
                 for i, prompt in enumerate(args.prompts)]
    output.mkdir(parents=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    report = {'created_by': 'hanjunyi',
              'scope': 'multi-prompt dialog ID/text/EOS exactness and prefill/decode speed',
              'order': args.order, 'arms': arms, 'guard_us': args.guard,
              'guard_by_arm': guards, 'mode_by_arm': {'A': args.mode_a, 'B': args.mode_b},
              'same_backend': args.same_backend,
              'diagnostic_only': (any(v not in (None, 100) for v in guards.values())
                                  or args.mode_a != 'fixed' or args.mode_b != 'fixed'),
              'production_promoted': False,
              'status': 'RUNNING', 'prompts': []}
    try:
        for case in cases:
            index, prompt = case['index'], case['prompt']
            entry = {'index': index, 'prompt': prompt, 'context_tokens': case['context_tokens'],
                     'runs': [], 'ids_exact': False,
                     'text_exact': False, 'eos_equal': False, 'pass': False}
            for repetition, arm in enumerate(args.order):
                run_dir = output / f'p{index}_{arm}_{repetition}'
                command = [sys.executable, '-I', str(ROOT / 'tools/generate.py'),
                           '--no-mtp', '--backend', 'fpga', '--gdn-backend', arms[arm],
                           '--moe-backend', 'batch', '--moe-prefill-groups',
                           '--expert-slots', str(args.slots),
                           '--fpga-wait-seconds', str(args.wait_seconds),
                           '--max-new-tokens', str(args.max_new_tokens),
                           '--output', str(run_dir)]
                if case['context_ids']:
                    command += ['--ids', case['context_ids']]
                else:
                    command += ['--prompt', prompt]
                if guards[arm] is not None:
                    command += ['--start-guard-us', str(guards[arm])]
                mode = args.mode_a if arm == 'A' else args.mode_b
                if mode != 'fixed':
                    command += ['--start-guard-mode', mode]
                started = time.perf_counter()
                with (output / f'p{index}_{arm}_{repetition}.log').open('w') as log:
                    proc = subprocess.run(command, cwd=str(ROOT), env=env,
                                          stdout=log, stderr=subprocess.STDOUT)
                log_text = (output / f'p{index}_{arm}_{repetition}.log').read_text(errors='replace')
                record = {'arm': arm, 'backend': arms[arm], 'guard_us': guards[arm],
                          'guard_mode': args.mode_a if arm == 'A' else args.mode_b,
                          'exitcode': proc.returncode,
                          'seconds': time.perf_counter() - started}
                if proc.returncode == 0:
                    data = json.loads((run_dir / 'run.json').read_text())
                    record.update(status=data.get('status'), generated_ids=data.get('generated_ids'),
                                  text=data.get('text'),
                                  prefill_tps=data.get('prefill_tokens_per_s'),
                                  decode_tps=data.get('decode_tokens_per_s'),
                                  wall_s=data.get('wall_s'),
                                  board_stats=data.get('board_stats'),
                                  zero_padding=data.get('zero_padding'),
                                  control_device=data.get('optimization', {}).get('control_device'),
                                  applied_guard_us=data.get('optimization', {}).get('start_guard_us'),
                                  applied_guard_mode=data.get('optimization', {}).get('start_guard_mode'))
                entry['runs'].append(record)
                print(json.dumps({k: record.get(k) for k in
                                  ('arm', 'exitcode', 'status', 'prefill_tps', 'decode_tps')},
                                 ensure_ascii=False), flush=True)
                if any(word in log_text for word in ('FPGA xdma0 is busy', 'already opened by PID',
                                                     'is unavailable; the driver node layout changed')):
                    report['hardware_unavailable'] = True
                    report['board_steps_stopped'] = 'No further board jobs; no retries or kills'
                    break
            good = [r for r in entry['runs'] if r['exitcode'] == 0 and r.get('status') == 'COMPLETED']
            if len(good) == len(args.order):
                first = good[0]
                entry['ids_exact'] = all(r['generated_ids'] == first['generated_ids'] for r in good)
                entry['text_exact'] = all(r['text'] == first['text'] for r in good)
                entry['eos_equal'] = all(r['generated_ids'][-1] == first['generated_ids'][-1] for r in good)
                for arm in ('A', 'B'):
                    group = [r for r in good if r['arm'] == arm]
                    if group:
                        entry[arm + '_mean_decode_tps'] = sum(r['decode_tps'] for r in group) / len(group)
                        entry[arm + '_mean_prefill_tps'] = sum(r['prefill_tps'] for r in group) / len(group)
                if 'A_mean_decode_tps' in entry and 'B_mean_decode_tps' in entry:
                    entry['decode_ratio'] = entry['B_mean_decode_tps'] / entry['A_mean_decode_tps']
            entry['pass'] = entry['ids_exact'] and entry['text_exact'] and entry['eos_equal']
            report['prompts'].append(entry)
            print(json.dumps({k: entry[k] for k in ('index', 'ids_exact', 'text_exact',
                                                    'eos_equal', 'pass')}, ensure_ascii=False), flush=True)
            if report.get('hardware_unavailable'):
                break
        if report.get('hardware_unavailable'):
            report['status'] = 'HARDWARE_UNAVAILABLE'
        else:
            report['status'] = 'PASS' if all(p['pass'] for p in report['prompts']) else 'FAIL'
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
