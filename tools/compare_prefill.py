# Created by hanjunyi
"""Same FPGA weights/input: grouped prefill vs serial, including decode continuation."""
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
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    bind_cpu();assets=Assets();outputs=[];states=[]
    for grouped in [False,True]:
        with FPGA() as board:
            provider=FPGALinear(assets,board);model=Decoder(assets,provider,[0,1,2,3])
            try:
                provider.cache.phase='prefill'
                if grouped:hidden=model.prefill([108386,3837])
                else:
                    for pos,token in enumerate([108386,3837]):
                        provider.cache.position=pos;hidden=model.step_hidden(token)
                outputs.append([hidden.copy(),model.step_hidden(3709).copy()])
                states.append([model.mixers[l].state.copy() for l in [0,1,2]])
            finally:provider.close()
    exact=all(np.array_equal(a,b) for a,b in zip(outputs[0],outputs[1]))
    state_exact=all(np.array_equal(a,b) for a,b in zip(states[0],states[1]))
    report={'created_by':'hanjunyi','status':'PASS' if exact and state_exact else 'FAIL',
            'prefill_hidden_exact':bool(np.array_equal(outputs[0][0],outputs[1][0])),
            'decode_hidden_exact':bool(np.array_equal(outputs[0][1],outputs[1][1])),
            'state_exact':state_exact,'scope':'same-FPGA two-token four-layer prefill plus one decode continuation'}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if report['status']!='PASS':raise SystemExit(1)

if __name__=='__main__':main()
