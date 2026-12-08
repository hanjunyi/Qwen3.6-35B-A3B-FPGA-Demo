# Created by hanjunyi
"""Isolate FPGA MTP arithmetic from target/LMhead/input semantics.

One FPGA session: same quantized main model, same prompt, same greedy target
head, same MTP q/scales. CPU-draft evaluates the MTP block in FP32 locally;
FPGA-draft uses NPU INT4 projections. Both share FPGALinear.argmax. This is a
diagnostic of arithmetic-induced draft disagreement, not model quality or speed.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.linear import FPGALinear,CPULinear
from runtime.model import Decoder
from runtime.fpga import FPGA
from runtime.mtp_assets import MTPAssets,MTPFPGALinear
from runtime.mtp import MTPPredictor
from runtime.speculative import SpeculativeDecoder,EOS
from runtime.host_policy import bind_cpu


class DiagnosticCPUMTP(CPULinear):
    def __init__(self,assets,main):
        super().__init__(assets)
        self.main=main

    def argmax(self,x,read_logits=False):
        return self.main.argmax(x,read_logits)


def generate(target,drafter,prompt,rows,tokens,steps=2):
    engine=SpeculativeDecoder(target,drafter,prompt,rows,steps)
    output=[engine.first()]
    while len(output)<tokens and output[-1] not in EOS:
        emitted=engine.round(tokens-len(output))
        if not emitted:break
        output.extend(emitted)
    return output,engine.report()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    p.add_argument('--tokens',type=int,default=16)
    p.add_argument('--steps',type=int,default=2)
    a=p.parse_args();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    if not 1<=a.tokens<=64 or not 1<=a.steps<=8:raise ValueError('Invalid token/steps')
    bind_cpu();assets=Assets();mtp=MTPAssets(assets)
    prompt=[108386,3837,3709,109266,6115,103724]
    report={'created_by':'hanjunyi','scope':'arithmetic isolation, not general acceptance benchmark',
            'status':'RUNNING','prompt_ids':prompt,'draft_steps':a.steps}
    model=None;fpga_draft=None;cpu_draft=None;provider=None
    try:
        with FPGA(wait_seconds=20) as board:
            provider=FPGALinear(assets,board,slots=85,mtp_assets=mtp)
            model=Decoder(assets,provider,gdn_backend='numpy',moe_backend='batch',moe_prefill_groups=True)
            rows=model.prefill(prompt,return_all=True)
            fpga_draft=MTPPredictor(mtp,MTPFPGALinear(mtp,provider))
            fpga_ids,fpga_stats=generate(model,fpga_draft,prompt,rows,a.tokens,a.steps)
            model.reset()
            rows=model.prefill(prompt,return_all=True)
            cpu_draft=MTPPredictor(mtp,DiagnosticCPUMTP(mtp,provider))
            cpu_ids,cpu_stats=generate(model,cpu_draft,prompt,rows,a.tokens,a.steps)
            report.update(fpga={'ids':fpga_ids,'stats':fpga_stats},
                          cpu={'ids':cpu_ids,'stats':cpu_stats},ids_exact=fpga_ids==cpu_ids)
            report['status']='COMPLETED_DIAGNOSTIC'
            print(json.dumps(report,indent=2),flush=True)
            model.close();model=None
            fpga_draft.close();fpga_draft=None
            cpu_draft.close();cpu_draft=None
            provider.close();provider=None
    except BaseException as exc:
        report['status']='ERROR';report['error']=str(exc);raise
    finally:
        if model:model.close()
        if fpga_draft:fpga_draft.close()
        if cpu_draft:cpu_draft.close()
        if provider:provider.close()
        out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
