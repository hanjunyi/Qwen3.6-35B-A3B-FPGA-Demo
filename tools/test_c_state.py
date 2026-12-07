# Created by hanjunyi
"""NPU conv and recurrent state sequence against same inputs CPUreference."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.fpga import FPGA
from runtime.assets import Assets
from runtime.c_state import DeviceGDN
from runtime.host_policy import bind_cpu
from tools.test_fpga_mvm import metrics


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--tokens',type=int,default=5);p.add_argument('--full',action='store_true');args=p.parse_args()
    if not 1<=args.tokens<=256:raise ValueError('Sequence length must be1..256')
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    bind_cpu();assets=Assets();ref=assets.gdn(0);rng=np.random.default_rng(14);checks=[]
    with FPGA(wait_seconds=20) as board:
        class Provider:pass
        provider=Provider();provider.board=board
        if args.full:
            from runtime.c_full import FullDeviceGDN
            implementation=FullDeviceGDN
        else:implementation=DeviceGDN
        device=implementation(provider,0,ref.conv,np.log(ref.rate),ref.dt,ref.norm)
        for token in range(args.tokens):
            inputs=(rng.normal(0,.2,8192).astype(np.float16),rng.normal(0,.2,4096).astype(np.float16),
                    rng.normal(0,.1,32).astype(np.float16),rng.normal(0,.1,32).astype(np.float16))
            expected=ref.step(*inputs);tick=time.perf_counter();actual=device.step(*inputs)
            m=metrics(actual,expected);m['state']=metrics(device.state.ravel(),ref.state.ravel())
            m.update(position=token,seconds=time.perf_counter()-tick)
            m['pass']=m['relative_l2']<.03 and m['state']['relative_l2']<.03
            checks.append(m);print(json.dumps(m),flush=True)
    report={'created_by':'hanjunyi','backend':'c-full' if args.full else 'c-hybrid',
        'scope':'synthetic projected inputs; output/state relative L2 each below0.03',
        'criteria':{'output_relative_l2':.03,'state_relative_l2':.03},
        'status':'PASS' if all(c['pass'] for c in checks) else 'FAIL','checks':checks}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n')
    if report['status']!='PASS':raise SystemExit(1)

if __name__=='__main__':main()
