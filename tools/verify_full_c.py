# Created by hanjunyi
"""One-shot verification runner. Keeps execution, accuracy and speed distinct.

It does not commit, push or retry busy hardware indefinitely. Board steps are
sequential. Failed tests remain in SUMMARY.json; no threshold is relaxed.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,help='New verification directory')
    parser.add_argument('--skip-board',action='store_true')
    args=parser.parse_args()
    output=Path(args.output).resolve()
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    report={'created_by':'hanjunyi','status':'RUNNING','steps':[],
            'scope':'Function/accuracy/performance gates are independent; C is experimental'}
    def run(name,command,kind):
        started=time.perf_counter()
        with (output/(name+'.log')).open('w') as log:
            process=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        step={'name':name,'kind':kind,'exitcode':process.returncode,'seconds':time.perf_counter()-started}
        report['steps'].append(step)
        (output/'SUMMARY.json').write_text(json.dumps(report,indent=2)+'\n')
        print(f'{name}: exit={process.returncode}, {step["seconds"]:.3f}s',flush=True)
        return process.returncode
    if run('build',[sys.executable,'-I',str(ROOT/'tools/build.py')],'build'):
        report['status']='BUILD_FAILED'
    else:
        for name in ['test_c_full_contract.py','test_c1_contract.py','test_c_validation.py','test_c_state_reset.py',
                     'test_cache_capacity.py','test_cpp_math.py','test_cpu_math.py','test_layout.py','test_expert_policy.py',
                     'test_moe_runtime.py','test_performance.py','test_native_half.py','test_fpga_lock.py','test_gdn_kn.py','test_gdn_kn_pack.py','test_gdn_zero_padding.py','test_gdn_km.py',
                     'test_compiled_schedule.py','test_act_table.py','test_fa_device.py','test_fa_offload.py','test_alignment_wave13.py','test_ln_switch.py','test_deployment.py']:
            run(name[:-3],[sys.executable,'-I',str(ROOT/'tests'/name)],'unit')
        if not args.skip_board:
            board_steps=[
                ('sequence32','tools/test_c_state.py',['--full','--tokens','32','--output',str(output/'sequence32.json')],'synthetic_accuracy'),
                ('execution','tools/verify_c_execution.py',['--output',str(output/'execution.json')],'execution'),
                ('real_layer16','tools/compare_c1_layer.py',['--gdn-backend','c-full','--tokens','16','--output',str(output/'real_layer16.json')],'strict_real_accuracy'),
                ('generation','tools/generate.py',['--no-mtp','--backend','fpga','--gdn-backend','c-full','--expert-slots','86',
                    '--fpga-wait-seconds','20','--prompt','你好，请用一句话介绍自己。','--max-new-tokens','64',
                    '--output',str(output/'generation')],'generation_performance'),
            ]
            for name,script,flags,kind in board_steps:
                rc=run(name,[sys.executable,'-I',str(ROOT/script),*flags],kind)
                log=(output/(name+'.log')).read_text()
                if 'FPGA xdma0 is busy' in log or 'already opened by PID' in log:
                    report['hardware_busy']=True
                    report['board_steps_stopped']='No further board jobs; coordinate with current user'
                    break
        else:report['board_skipped']=True
        failures=[s['name'] for s in report['steps'] if s['exitcode']]
        report['status']='CHECKS_HAVE_FAILURES' if failures else 'CHECKS_PASSED_FOR_REQUESTED_SCOPE'
        report['failures']=failures
    report['committed']=False
    (output/'SUMMARY.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Summary:',output/'SUMMARY.json',flush=True)
    if report['status'] not in ('CHECKS_PASSED_FOR_REQUESTED_SCOPE',):raise SystemExit(1)

if __name__=='__main__':main()
