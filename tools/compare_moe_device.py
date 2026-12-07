# Created by hanjunyi
"""Compare old BN/device-sum arithmetic with committed exact batch MoE.

Gate/up/product boundaries unchanged. Reports weighted sum error separately
from performance; fixed relativeL2 gate1%, no broad model acceptance claim.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.linear import FPGALinear
from runtime.host_policy import bind_cpu


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--real-layer',action='store_true');a=p.parse_args()
    output=Path(a.output)
    if output.exists():raise FileExistsError(output)
    bind_cpu();assets=Assets();checks=[];report={'created_by':'hanjunyi','scope':'weightedMoE microtests only, fixed1%relativeL2', 'status':'RUNNING'}
    try:
        with FPGA(wait_seconds=20) as board:
            provider=FPGALinear(assets,board,slots=86)
            try:
                t=time.perf_counter();provider.prepare_moe_device();report['BN_setup_s']=time.perf_counter()-t
                rng=np.random.default_rng(25)
                for layer in [0,1,10,39]:
                    ids=[255,0,1,4,17,61,128,200];provider.begin_experts(layer,ids)
                    prefixes=[f'block{layer:02d}.mlp.experts.{e}' for e in ids]+[f'block{layer:02d}.mlp.shared_expert']
                    x=(rng.normal(0,.2,2048)).astype(np.float16).astype(np.float32)
                    weights=rng.uniform(.01,1,8).astype(np.float32);weights/=weights.sum()
                    t=time.perf_counter();values=provider.expert_batch(x,prefixes,True);batch_s=time.perf_counter()-t
                    expected=np.zeros(2048,np.float32)
                    for rank,w in enumerate(weights):expected+=values[rank]*w
                    before=board.stats.copy();t=time.perf_counter()
                    routed,shared=provider.expert_device_sum(x,prefixes,weights);device_s=time.perf_counter()-t
                    rel=float(np.linalg.norm(routed-expected)/max(float(np.linalg.norm(expected)),1e-30))
                    check={'layer':layer,'relative_l2':rel,'max_abs':float(np.max(np.abs(routed-expected))),
                        'shared_relative_l2':float(np.linalg.norm(shared-values[-1])/max(float(np.linalg.norm(values[-1])),1e-30)),
                        'batch_s':batch_s,'device_s':device_s,'pass':bool(np.isfinite(routed).all() and rel<.01),
                        'device_dma_calls':board.stats['dma_calls']-before['dma_calls']}
                    checks.append(check);print(json.dumps(check),flush=True)
                if a.real_layer:
                    from runtime.model import Decoder
                    reference=Decoder(assets,provider,[0],moe_backend='batch')
                    device=Decoder(assets,provider,[0],moe_backend='device')
                    try:
                        for position,token in enumerate(([108386,3837,3709,109266,6115,103724,95974,96359]*2)):
                            expected=reference.step_hidden(token);actual=device.step_hidden(token)
                            rel=float(np.linalg.norm(actual-expected)/max(float(np.linalg.norm(expected)),1e-30))
                            checks.append({'kind':'real_layer','position':position,'relative_l2':rel,
                                'route_ids_equal':reference.last_routes[0][0]==device.last_routes[0][0],
                                'pass':bool(np.isfinite(actual).all() and rel<.01)})
                    finally:reference.close();device.close()
            finally:provider.close()
        report['status']='PASS' if all(c['pass'] for c in checks) else 'FAIL'
    except BaseException as exc:report['status']='ERROR';report['error']=str(exc);raise
    finally:
        report['checks']=checks;output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(report,indent=2)+'\n')
    if report['status']!='PASS':raise SystemExit(1)

if __name__=='__main__':main()
