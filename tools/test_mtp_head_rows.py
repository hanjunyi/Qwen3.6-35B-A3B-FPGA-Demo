# Created by hanjunyi
"""Multirow LM head IDs versus serial single-row hardware argmax, one lock."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.linear import FPGALinear
from runtime.fpga import FPGA
from runtime.host_policy import bind_cpu


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    bind_cpu();assets=Assets();report={'created_by':'hanjunyi','status':'RUNNING','checks':[]}
    try:
        with FPGA(wait_seconds=20) as board:
            provider=FPGALinear(assets,board,slots=24)
            try:
                rng=np.random.default_rng(9)
                for count in [1,2,3,9]:
                    x=rng.normal(0,.1,(count,2048)).astype(np.float16).astype(np.float32)
                    # DeviceLN allrows vs identical deviceLN one-row: independent
                    # of CPUepsilon differences. Gain packs contiguous8lanes/port.
                    gain=(1+assets.norm('model.norm',2048)).astype('<f2')
                    norm=(gain.view('<u2').astype('<u4')<<16).reshape(8,32,8).transpose(1,0,2).copy()
                    board.upload(norm,0x0d900000)
                    multi_norm=board.mtp_norm_rows(x,0x0d900000)
                    single_norm=np.concatenate([board.mtp_norm_rows(row,0x0d900000) for row in x])
                    if not np.array_equal(multi_norm,single_norm):raise ValueError('Multirow LN differs from single-row device LN')
                    expected=[provider.argmax(row)[0] for row in x]
                    scaled=np.stack([provider._scaled(row)[0] for row in x])
                    got=board.mtp_head_rows(scaled,provider.resident['lm_head'],provider._bn(248320))
                    check={'rows':count,'expected_ids':expected,'ids':got,'pass':got==expected}
                    report['checks'].append(check);print(json.dumps(check),flush=True)
            finally:provider.close()
        report['status']='PASS' if all(c['pass'] for c in report['checks']) else 'FAIL'
    except BaseException as exc:report['status']='ERROR';report['error']=str(exc);raise
    finally:
        out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n')
    if report['status']!='PASS':raise SystemExit(1)

if __name__=='__main__':main()
