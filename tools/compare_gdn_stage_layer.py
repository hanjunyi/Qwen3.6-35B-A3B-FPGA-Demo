# Created by hanjunyi
"""Teacher-forced layer exact check: staged vs original C, no precision relaxation.

Sequential decoders share board weights but never own a layer's state at once.
This checks schedule equivalence, not C-vs-CPU numerical accuracy.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.linear import FPGALinear
from runtime.model import Decoder
from runtime.host_policy import bind_cpu


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    p.add_argument('--tokens',type=int,default=16);p.add_argument('--hybrid',action='store_true')
    p.add_argument('--kn',action='store_true',help='Compare K-narrow backend against staged C')
    a=p.parse_args();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    if not 1<=a.tokens<=128:raise ValueError('Tokens must be1..128')
    if a.kn and a.hybrid:raise ValueError('--kn requires full-C numeric graphs')
    bind_cpu();assets=Assets();ids=[108386,3837,3709,109266,6115,103724,95974,96359]
    report={'created_by':'hanjunyi','scope':'one teacherforced GDN+MoE layer; original C vs stage exact, NOT CPUreference accuracy',
            'status':'RUNNING','checks':[]};model=None;provider=None
    try:
        with FPGA(wait_seconds=20) as board:
            provider=FPGALinear(assets,board,slots=86)
            backend='c-hybrid' if a.hybrid else 'c-full'
            expected_backend=backend+'-stage' if a.kn else backend
            candidate_backend='c-k-narrow' if a.kn else backend+'-stage'
            expected=[]
            model=Decoder(assets,provider,[0],gdn_backend=expected_backend,moe_backend='batch')
            for i in range(a.tokens):
                hidden=model.step_hidden(ids[i%len(ids)])
                expected.append((hidden.copy(),model.mixers[0].state.copy(),model.last_routes[0]))
            model.close();model=None
            model=Decoder(assets,provider,[0],gdn_backend=candidate_backend,moe_backend='batch')
            for i in range(a.tokens):
                hidden=model.step_hidden(ids[i%len(ids)]);state=model.mixers[0].state
                h,s,route=expected[i]
                check={'position':i,'hidden_exact':bool(np.array_equal(h,hidden)),
                       'state_exact':bool(np.array_equal(s,state)),'routes_exact':route==model.last_routes[0],
                       'hidden_max_abs':float(np.max(np.abs(h-hidden)))}
                check['pass']=check['hidden_exact'] and check['state_exact'] and check['routes_exact']
                report['checks'].append(check)
            model.close();model=None
            provider.close();provider=None
        report['status']='PASS' if all(c['pass'] for c in report['checks']) else 'FAIL'
    except BaseException as exc:report['status']='ERROR';report['error']=str(exc);raise
    finally:
        if model:model.close()
        if provider:provider.close()
        out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    if report['status']!='PASS':raise SystemExit(1)

if __name__=='__main__':main()
