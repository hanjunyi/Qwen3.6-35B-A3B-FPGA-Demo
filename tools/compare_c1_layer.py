# Created by hanjunyi
"""Identical teacher-forced tokens and FPGA projections: NumPy/CPP/C1 comparison."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.linear import FPGALinear
from runtime.model import Decoder
from runtime.fpga import FPGA
from runtime.host_policy import bind_cpu
from tools.test_fpga_mvm import metrics


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--gdn-backend',choices=['cpp','c1','c1-fused','c-hybrid','c-full','c-hybrid-stage','c-full-stage','c-k-narrow','c-k-multihead'],default='c1-fused')
    p.add_argument('--tokens',type=int,default=8);args=p.parse_args()
    if not 1<=args.tokens<=128:raise ValueError('Token count must be1..128')
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    bind_cpu();assets=Assets();ids=[108386,3837,3709,109266,6115,103724,95974,96359]
    checks=[]
    with FPGA(wait_seconds=20) as board:
        provider=FPGALinear(assets,board,slots=24,c1_fused=args.gdn_backend=='c1-fused')
        try:
            reference=Decoder(assets,provider,[0],gdn_backend='numpy')
            actual=Decoder(assets,provider,[0],gdn_backend=args.gdn_backend)
            for position in range(args.tokens):
                token=ids[position%len(ids)]
                expected=reference.step_hidden(token);out=actual.step_hidden(token)
                state_ref=reference.mixers[0].state
                state_actual=actual.mixers[0].state
                m=metrics(out,expected);m['state']=metrics(state_actual.ravel(),state_ref.ravel())
                m.update(position=position,token=token,
                    route_ids_equal=reference.last_routes[0][0]==actual.last_routes[0][0],
                    route_weights_equal=reference.last_routes[0][1]==actual.last_routes[0][1])
                m['pass']=m['relative_l2']<.05 and m['state']['relative_l2']<.001
                checks.append(m);print(json.dumps(m),flush=True)
            report={'created_by':'hanjunyi','gdn_backend':args.gdn_backend,'checks':checks,
                    'status':'PASS' if all(c['pass'] for c in checks) else 'FAIL',
                    'scope':'one GDN+MoE layer, teacher-forced; does not establish full model accuracy'}
        finally:
            for model in [locals().get('reference'),locals().get('actual')]:
                if model:
                    for mixer in model.mixers.values():
                        if hasattr(mixer,'close'):mixer.close()
            provider.close()
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n')
    if report['status']!='PASS':raise SystemExit(1)

if __name__=='__main__':main()
