# Created by hanjunyi
"""One-shot K-narrow regression with separate host, exactness and accuracy gates.

No threshold is relaxed, no FPGA process is killed, no lock is removed and no
commit is made. Board steps use finite waits and stop immediately when busy.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--skip-board', action='store_true')
    parser.add_argument('--include-guard-diagnostics', action='store_true',
                        help='Add diagnostic guard100-vs-50 dialog pairs (default guard unchanged)')
    parser.add_argument('--include-flush-diagnostics', action='store_true',
                        help='Add diagnostic fixed-vs-flush start-mode dialog pairs (default unchanged)')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'steps': [], 'committed': False}
    def run(name, command, kind):
        started = time.perf_counter()
        with (output / (name + '.log')).open('w') as log:
            proc = subprocess.run(command, cwd=str(ROOT), env=env, stdout=log,
                                  stderr=subprocess.STDOUT)
        step = {'name': name, 'kind': kind, 'exitcode': proc.returncode,
                'seconds': time.perf_counter() - started}
        report['steps'].append(step)
        (output / 'SUMMARY.json').write_text(json.dumps(report, indent=2) + '\n')
        print(f'{name}: exit={proc.returncode}, {step["seconds"]:.3f}s', flush=True)
        return proc.returncode, (output / (name + '.log')).read_text(errors='replace')
    run('build', [sys.executable, '-I', str(ROOT / 'tools/build.py')], 'build')
    for name in ['test_gdn_kn.py', 'test_gdn_kn_pack.py', 'test_gdn_zero_padding.py', 'test_c_full_contract.py', 'test_c_state_reset.py',
                 'test_c_validation.py', 'test_cpu_math.py', 'test_layout.py',
                 'test_compiled_schedule.py', 'test_act_table.py','test_fa_device.py','test_fa_offload.py','test_alignment_wave13.py','test_gdn_alignment_wave15.py','test_ln_switch.py', 'test_deployment.py']:
        run(name[:-3], [sys.executable, '-I', str(ROOT / 'tests' / name)], 'unit')
    run('ticket_chronology', [sys.executable, '-I', str(ROOT / 'tools/verify_gdn_tickets.py'),
                              '--output', str(output / 'ticket_chronology.json')], 'unit')
    if not args.skip_board:
        board_steps = [
            ('board_exact', [sys.executable, '-I', str(ROOT / 'tools/compare_gdn_kn.py'),
                             '--tokens', '8', '--output', str(output / 'board_exact.json')]),
            ('board_burst_ab', [sys.executable, '-I', str(ROOT / 'tools/compare_gdn_kn_burst.py'),
                                '--tokens', '8', '--output', str(output / 'board_burst_ab.json')]),
            ('board_mvm_burst_ab', [sys.executable, '-I', str(ROOT / 'tools/compare_gdn_mvm_burst.py'),
                                    '--tokens', '8', '--output', str(output / 'board_mvm_burst_ab.json')]),
            ('board_zero_padding_ab', [sys.executable, '-I', str(ROOT / 'tools/compare_gdn_zero_padding.py'),
                                       '--tokens', '8', '--output', str(output / 'board_zero_padding_ab.json')]),
            ('kv_gap_diagnostic', [sys.executable, '-I', str(ROOT / 'tools/diagnose_fa_kv.py'),
                                   '--steps', '4', '--output', str(output / 'kv_gap_diagnostic.json')]),
            ('moe_merge_ab', [sys.executable, '-I', str(ROOT / 'tools/compare_moe_merge.py'),
                              '--output', str(output / 'moe_merge_ab.json')]),
            ('fa_cumulative_diagnostic', [sys.executable, '-I', str(ROOT / 'tools/compare_fa_cumulative.py'),
                                          '--steps', '4', '--output', str(output / 'fa_cumulative.json')]),
            ('fa_slots_diagnostic', [sys.executable, '-I', str(ROOT / 'tools/compare_fa_slots.py'),
                                     '--steps', '4', '--output', str(output / 'fa_slots.json')]),
            ('fa_offload_ab', [sys.executable, '-I', str(ROOT / 'tools/compare_fa_offload.py'),
                               '--steps', '4', '--output', str(output / 'fa_offload_ab.json')]),
            ('fa_rope_format', [sys.executable, '-I', str(ROOT / 'tools/probe_fa_rope.py'),
                                '--output', str(output / 'fa_rope_format.json')]),
            ('dialog_alignment', [sys.executable, '-I', str(ROOT / 'tools/compare_gdn_dialogs.py'),
                                  '--prompts', '你好，请用一句话介绍自己。', '请用一句话介绍北京。',
                                  '--order', 'AB', '--max-new-tokens', '8',
                                  '--output', str(output / 'dialog_alignment')])
        ]
        if args.include_flush_diagnostics:
            board_steps.append(
                ('flush_dialogs', [sys.executable, '-I', str(ROOT / 'tools/compare_gdn_dialogs.py'),
                                   '--same-backend', 'c-k-narrow', '--mode-b', 'flush',
                                   '--order', 'AB', '--prompts', '你好，请用一句话介绍自己。',
                                   '--max-new-tokens', '8',
                                   '--output', str(output / 'flush_dialogs')]))
        if args.include_guard_diagnostics:
            board_steps.append(
                ('guard50_dialogs', [sys.executable, '-I', str(ROOT / 'tools/compare_gdn_dialogs.py'),
                                     '--same-backend', 'c-k-narrow', '--guard-a', '100',
                                     '--guard-b', '50', '--order', 'AB',
                                     '--prompts', '你好，请用一句话介绍自己。',
                                     '--max-new-tokens', '8',
                                     '--output', str(output / 'guard50_dialogs')]))
        for name, command in board_steps:
            rc, log = run(name, command, 'board_exactness')
            if 'FPGA xdma0 is busy' in log or 'already opened by PID' in log:
                report['hardware_busy'] = True
                report['board_steps_stopped'] = 'No further board jobs; coordinate with current user'
                break
            if 'is unavailable; the driver node layout changed' in log:
                report['hardware_unavailable'] = True
                report['board_steps_stopped'] = 'No further board jobs; validated CSR device must be restored'
                break
    failures = [s['name'] for s in report['steps'] if s['exitcode']]
    report['status'] = 'CHECKS_HAVE_FAILURES' if failures else 'CHECKS_PASSED_FOR_REQUESTED_SCOPE'
    report['failures'] = failures
    (output / 'SUMMARY.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Summary:', output / 'SUMMARY.json', flush=True)
    if report['status'] != 'CHECKS_PASSED_FOR_REQUESTED_SCOPE':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
