# Created by hanjunyi
"""Forced rejection validates target GDN/history/KV exact rollback, one board.

Toy drafts deliberately wrong; real target layers/projections/multirow LM head.
Does not establish MTP draft quality or CPU-vs-FPGA numerical accuracy.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.linear import FPGALinear
from runtime.model import Decoder
from runtime.speculative import SpeculativeDecoder
from runtime.state_checkpoint import checkpoint,restore
from runtime.host_policy import bind_cpu


class WrongDraft:
    def __init__(self):self.position=0;self.wrong=0
    def snapshot(self):return self.position
    def restore(self,p):self.position=p
    def step(self,hidden,token,position,draft=False):
        if position!=self.position:raise ValueError('Bad toy draft position')
        self.position+=1;return hidden
    def token(self,hidden):return self.wrong


def equal_state(a,b):
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):
        # Native padding generation is a session epoch, not target-model state.
        keys=[k for k in a if k!='generation']
        return set(keys)=={k for k in b if k!='generation'} and all(equal_state(a[k],b[k]) for k in keys)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal_state(x,y) for x,y in zip(a,b))
    return a==b


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--gdn-backend',choices=['numpy','cpp','c-full-stage','c-hybrid','c-k-narrow'],default='numpy')
    a=p.parse_args();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    bind_cpu();report={'created_by':'hanjunyi','scope':'forced rejection exact target-state rollback','backend':a.gdn_backend,'status':'RUNNING'}
    try:
        with FPGA(wait_seconds=20) as board:
            assets=Assets();provider=FPGALinear(assets,board,slots=24)
            model=None
            try:
                model=Decoder(assets,provider,[0,1,2,3],gdn_backend=a.gdn_backend,moe_backend='batch',moe_prefill_groups=True)
                tokens=[108386,3837];rows=model.prefill(tokens,return_all=True)
                drafter=WrongDraft();engine=SpeculativeDecoder(model,drafter,tokens,rows,2,verify='batch')
                pending=engine.first();initial=checkpoint(model)
                expected_hidden=model.step_hidden(pending);expected=int(model.lm_token(expected_hidden)[0])
                expected_state=checkpoint(model)
                # Include one next decoder step to expose stale rejected KV/history.
                next_hidden=model.step_hidden(expected).copy()
                restore(model,initial);drafter.wrong=(expected+123)%248320
                emitted=engine.round(10)
                actual_state=checkpoint(model)
                actual_next=model.step_hidden(emitted[-1])
                report.update(emitted=emitted,expected_token=expected,
                    correct_output=emitted==[expected],state_exact=equal_state(expected_state,actual_state),
                    next_hidden_exact=bool(np.array_equal(next_hidden,actual_next)),speculative=engine.report())
                report['status']='PASS' if all(report[k] for k in ['correct_output','state_exact','next_hidden_exact']) else 'FAIL'
            finally:
                if model:model.close()
                provider.close()
    except BaseException as exc:report['status']='ERROR';report['error']=str(exc);raise
    finally:
        out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    if report['status']!='PASS':raise SystemExit(1)

if __name__=='__main__':main()
