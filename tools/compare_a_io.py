# Created by hanjunyi
"""Same FPGA inputs: native/no-clear vs original Python/clear projections."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.fpga import FPGA
from runtime.assets import Assets
from runtime.layout import pack_weight
from runtime.host_policy import bind_cpu


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    bind_cpu();rng=np.random.default_rng(14);checks=[]
    with FPGA() as board:
        for i,o in [(128,512),(2048,32),(2048,512),(2048,8192),(4096,2048)]:
            q=rng.integers(-7,8,(o,i),dtype=np.int32);s=rng.uniform(.01,.03,(o,i//128)).astype(np.float16)
            board.upload(pack_weight(q,s),0x100000)
            for token in range(3):
                x=rng.normal(0,.1,i).astype(np.float16)
                board.native_io=False;board.debug_clear=True;reference=board.mvm(x,i,o,0x100000)
                board.native_io=True;board.debug_clear=False;actual=board.mvm(x,i,o,0x100000)
                checks.append(dict(chin=i,chout=o,iteration=token,exact=bool(np.array_equal(actual,reference)),
                    max_abs=float(np.max(np.abs(actual-reference))),
                    relative_l2=float(np.linalg.norm(actual-reference)/max(np.linalg.norm(reference),1e-30))))
    report={'created_by':'hanjunyi','status':'PASS' if all(c['exact'] for c in checks) else 'FAIL','checks':checks}
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if report['status']!='PASS':raise SystemExit(1)

if __name__=='__main__':main()
