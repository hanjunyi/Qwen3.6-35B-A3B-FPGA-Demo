# Created by hanjunyi
"""Real quantized MTP vs ordinarygreedy: IDs and final recurrent state exact.

One sharedFPGA lock; allruntime assets local. Generation mathematical accuracy
versus originalcheckpoint is separate, as are measured acceptance/speed results.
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
from runtime.mtp_assets import MTPAssets,MTPFPGALinear
from runtime.mtp import MTPPredictor
from runtime.speculative import SpeculativeDecoder,EOS
from runtime.state_checkpoint import checkpoint
from runtime.host_policy import bind_cpu
from tools.test_mtp_rollback import equal_state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True);p.add_argument('--tokens',type=int,default=8)
    p.add_argument('--verify',choices=['serial','batch'],default='serial')
    a=p.parse_args();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    if not 1<=a.tokens<=32:raise ValueError('Invalid generation test size')
    bind_cpu();assets=Assets();mtpassets=MTPAssets(assets)
    report={'created_by':'hanjunyi','scope':'same FPGA greedy equivalence IDs/finalstate, not checkpoint-model quality',
            'verification':a.verify,'status':'RUNNING'}
    model=None;drafter=None;provider=None
    try:
        with FPGA(wait_seconds=20) as board:
            provider=FPGALinear(assets,board,slots=85,mtp_assets=mtpassets)
            model=Decoder(assets,provider,gdn_backend='numpy',moe_backend='batch',moe_prefill_groups=True)
            prompt=[108386,3837]
            rows=model.prefill(prompt,return_all=True);hidden=rows[-1]
            expected=[]
            for i in range(a.tokens):
                if i:hidden=model.step_hidden(expected[-1])
                expected.append(int(model.lm_token(hidden,False)[0]))
                if expected[-1] in EOS:break
            expected_state=checkpoint(model)
            model.reset();rows=model.prefill(prompt,return_all=True)
            drafter=MTPPredictor(mtpassets,MTPFPGALinear(mtpassets,provider))
            engine=SpeculativeDecoder(model,drafter,prompt,rows,steps=2,verify=a.verify)
            actual=[engine.first()]
            while len(actual)<a.tokens and actual[-1] not in EOS:
                actual.extend(engine.round(a.tokens-len(actual)))
            actual_state=checkpoint(model)
            report.update(expected_ids=expected,ids=actual,ids_exact=actual==expected,
                          target_state_exact=equal_state(expected_state,actual_state),mtp=engine.report())
            report['status']='PASS' if report['ids_exact'] and report['target_state_exact'] else 'FAIL'
            model.close();model=None;drafter.close();drafter=None;provider.close();provider=None
    except BaseException as exc:report['status']='ERROR';report['error']=str(exc);raise
    finally:
        if model:model.close()
        if drafter:drafter.close()
        if provider:provider.close()
        out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    if report['status']!='PASS':raise SystemExit(1)

if __name__=='__main__':main()
