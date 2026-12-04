# Created by hanjunyi
"""Build indexed layer stores from local deployment matrices (no legacy reads)."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets


def main():
    assets=Assets();output=assets.root/'experts_packed';output.mkdir(exist_ok=True)
    sizes=[assets.manifest['weights']['block00.mlp.experts.0.'+p]['bytes_per_port']
           for p in ['gate_proj','up_proj','down_proj']]
    for layer in range(40):
        target=output/f'BLOCK{layer:02d}.pack'
        if target.exists():raise FileExistsError(target)
        temporary=target.with_suffix('.tmp')
        with temporary.open('wb') as f:
            for expert in range(256):
                p=f'block{layer:02d}.mlp.experts.{expert}'
                parts=[assets.packed(p+'.'+suffix,i,o) for suffix,i,o in
                       [('gate_proj',2048,512),('up_proj',2048,512),('down_proj',512,2048)]]
                record=np.concatenate(parts,axis=1)
                f.write(record.tobytes())
        temporary.replace(target);print('packed layer',layer,flush=True)
    (output/'index.json').write_text(json.dumps({'created_by':'hanjunyi','format':'expert-port-gate-up-down-v1',
        'layers':40,'experts':256,'ports':32,'projection_bytes_per_port':sizes},indent=2)+'\n')

if __name__=='__main__':main()
