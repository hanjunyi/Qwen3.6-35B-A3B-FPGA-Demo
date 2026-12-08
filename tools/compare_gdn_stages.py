# Created by hanjunyi
"""Same-board recurrence schedule comparison; all32head state diagnostic.

No generation quality claim. Requires exact outputs/state relative to committed
C arithmetic. Diagnostic errors are recorded, never used to relax exactness.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.fpga import FPGA
from runtime.assets import Assets
from runtime.c_state import DeviceGDN
from runtime.c_full import FullDeviceGDN
from runtime.gdn_stage import StageHybridGDN,StageFullGDN
from runtime.host_policy import bind_cpu


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--tokens',type=int,default=8)
    p.add_argument('--full',action='store_true');args=p.parse_args();out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    if not 1<=args.tokens<=128:raise ValueError('Invalid sequence length')
    bind_cpu();assets=Assets();ref=assets.gdn(0);rng=np.random.default_rng(31)
    inputs=[(rng.normal(0,.2,8192).astype(np.float16),rng.normal(0,.2,4096).astype(np.float16),
             rng.normal(0,.1,32).astype(np.float16),rng.normal(0,.1,32).astype(np.float16)) for _ in range(args.tokens)]
    report={'created_by':'hanjunyi','status':'RUNNING','full':args.full,'checks':[]}
    try:
        with FPGA(wait_seconds=20) as board:
            class Provider:pass
            provider=Provider();provider.board=board
            original=FullDeviceGDN if args.full else DeviceGDN
            staged=StageFullGDN if args.full else StageHybridGDN
            expected=[];states=[];times=[];launches=[]
            device=original(provider,0,ref.conv,np.log(ref.rate),ref.dt,ref.norm)
            try:
                for item in inputs:
                    first=board.lib.q36_launches(board.handle);t=time.perf_counter()
                    expected.append(device.step(*item));times.append(time.perf_counter()-t)
                    launches.append(board.lib.q36_launches(board.handle)-first);states.append(device.state.copy())
            finally:device.close()
            device=staged(provider,0,ref.conv,np.log(ref.rate),ref.dt,ref.norm)
            try:
                for i,item in enumerate(inputs):
                    first=board.lib.q36_launches(board.handle);t=time.perf_counter();actual=device.step(*item)
                    elapsed=time.perf_counter()-t;count=board.lib.q36_launches(board.handle)-first;state=device.state
                    rel=float(np.linalg.norm(actual-expected[i])/max(float(np.linalg.norm(expected[i])),1e-30))
                    srel=float(np.linalg.norm(state-states[i])/max(float(np.linalg.norm(states[i])),1e-30))
                    check={'position':i,'relative_l2':rel,'state_relative_l2':srel,'exact':bool(np.array_equal(actual,expected[i]) and np.array_equal(state,states[i])),
                        'baseline_s':times[i],'staged_s':elapsed,'baseline_launches':launches[i],'staged_launches':count,
                        'pass':bool(np.isfinite(actual).all() and np.isfinite(state).all()
                                    and np.array_equal(actual,expected[i]) and np.array_equal(state,states[i]))}
                    report['checks'].append(check);print(json.dumps(check),flush=True)
            finally:device.close()
        report['status']='PASS' if all(c['pass'] for c in report['checks']) else 'FAIL'
    except BaseException as exc:report['status']='ERROR';report['error']=str(exc);raise
    finally:
        out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n')
    if report['status']!='PASS':raise SystemExit(1)

if __name__=='__main__':main()
