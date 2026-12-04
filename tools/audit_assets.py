# Created by hanjunyi
"""Validate all local deployment file sizes; sample matrices without full dequantization."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.layout import unpack_weight


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    assets=Assets();issues=[];count=0
    for name,info in assets.manifest['weights'].items():
        try:
            path=assets.root/info['path']
            if path.stat().st_size!=32*info['bytes_per_port']:raise ValueError('Packed file size mismatch')
            chout,chin=info['chout'],info['chin'];records=(chout+31)//32
            per_row=info['bytes_per_port']//records
            p=np.memmap(path,dtype=np.uint8,mode='r',shape=(32,info['bytes_per_port']))
            for row in sorted({0,records//2,records-1}):
                q,s=unpack_weight(p[:,row*per_row:(row+1)*per_row],32,chin)
                if q.min()<-7 or q.max()>7 or not np.isfinite(s).all() or (s<0).any():
                    raise ValueError('Invalid sampled signed weights/scales')
            count+=1
        except Exception as exc:issues.append({'name':name,'error':str(exc)})
    for name,path in assets.manifest['norms'].items():
        a=np.fromfile(assets.root/path,dtype='<f2')
        if not np.isfinite(a).all():issues.append({'name':name,'error':'Nonfinite norm'})
    report={'created_by':'hanjunyi','status':'PASS' if not issues else 'FAIL','checked_matrices':count,
            'scope':'Every local packed file size, first/middle/last output block scales and weights, all norms',
            'issues':issues}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
    if issues:raise SystemExit(1)

if __name__=='__main__':main()
