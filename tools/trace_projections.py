# Created by hanjunyi
"""Compare each FPGA projection against CPU using the EXACT same input."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.linear import CPULinear,FPGALinear
from runtime.model import Decoder
from runtime.fpga import FPGA
from tools.test_fpga_mvm import metrics


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    os.sched_setaffinity(0,{14});a=Assets();checks=[]
    with FPGA() as board:
        fpga=FPGALinear(a,board);cpu=CPULinear(a)
        class Trace:
            def __call__(self,name,x,i,o,*args):
                actual=fpga(name,x,i,o,*args);expected=cpu(name,x,i,o,*args)
                m=metrics(actual,expected)
                m.update({'name':name,'chin':i,'chout':o,'input_max':float(np.max(np.abs(x))),
                          'reference_max':float(np.max(np.abs(expected)))})
                checks.append(m)
                if m['relative_l2']>.03:print(json.dumps(m),flush=True)
                return actual
            def group(self, graph, x, projections):
                return [self(name, x, i, o) for name, i, o in projections]
            def begin_experts(self, layer, ids):
                fpga.begin_experts(layer, ids)
        d=Decoder(a,Trace(),[0,1,2,3])
        for token in [108386,3837]:d.step_hidden(token)
        report={'created_by':'hanjunyi','checks':checks,'scope':'CPU projection uses identical FPGA-side input',
                'board_stats':board.stats}
    output.write_text(json.dumps(report,indent=2)+'\n')
    print('worst projections:',json.dumps(sorted(checks,key=lambda x:x['relative_l2'],reverse=True)[:8]),flush=True)

if __name__=='__main__':main()
