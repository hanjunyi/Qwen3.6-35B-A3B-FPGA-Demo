# Created by hanjunyi
"""Board checks: hardwareargmax vs same-run full logits; fused expert vs reference."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.linear import FPGALinear,CPULinear
from runtime.cpu_math import rms_norm,silu
from runtime.host_policy import bind_cpu
from tools.test_fpga_mvm import metrics


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    bind_cpu();assets=Assets();rng=np.random.default_rng(24);checks=[]
    with FPGA() as board:
        provider=FPGALinear(assets,board)
        try:
            for i in range(3):
                x=rng.normal(0,.3,2048).astype(np.float16)
                token,logits=provider.argmax(x,True)
                test=dict(kind='argmax',case=i,hardware=token,software=int(np.argmax(logits)))
                test['pass']=test['hardware']==test['software'];checks.append(test);print(json.dumps(test),flush=True)
            x=rms_norm(assets.embedding(108386),assets.norm('block00.post_attention_layernorm',2048)).astype(np.float16)
            provider.begin_experts(0,list(range(8)))
            for expert in [0,1,7]:
                prefix=f'block00.mlp.experts.{expert}'
                gate,up=provider.group('qwen36_moe_gate_up',x,[(prefix+'.gate_proj',2048,512),(prefix+'.up_proj',2048,512)])
                expected=provider(prefix+'.down_proj',silu(gate)*up,512,2048)
                actual=provider.expert_fused(x,prefix)
                test=metrics(actual,expected);test.update(kind='expert',expert=expert)
                test['pass']=test['relative_l2']<.03;checks.append(test);print(json.dumps(test),flush=True)
        finally:provider.close()
    report={'created_by':'hanjunyi','checks':checks,'all_pass':all(c['pass'] for c in checks)}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
