# Created by hanjunyi
"""Same-board exact MoE micro/layer comparison with committed serial arithmetic.

Holds the shared lock once; no parallel jobs. No model CPU accuracy claim.
Includes routed and always-resident shared expert, mixed scaling, chronological
state and original Top8 contribution order. Record failures, never overwrite.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.linear import FPGALinear
from runtime.model import Decoder
from runtime.cpu_math import rms_norm,silu
from runtime.host_policy import bind_cpu


def delta(after,before):
    return {k:after[k]-before.get(k,0) for k in ('dma_calls','dma_bytes','dma_s','mvm_s','mvms')}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    p.add_argument('--micro-only',action='store_true')
    p.add_argument('--prefill-groups',action='store_true',help='Verify cross-expert grouped batching')
    p.add_argument('--expert-slots',type=int,default=86,help='Use8 to exercise staging/eviction lifetime')
    p.add_argument('--fpga-wait-seconds',type=float,default=0)
    a=p.parse_args();output=Path(a.output)
    if output.exists():raise FileExistsError(output)
    bind_cpu();assets=Assets();report={'created_by':'hanjunyi','scope':'Same-board serial/batch equivalence, not CPU-model accuracy',
                                     'checks':[],'status':'RUNNING',
                                     'prefill_groups':a.prefill_groups,'expert_slots':a.expert_slots}
    provider=None;model=None
    try:
        with FPGA(wait_seconds=a.fpga_wait_seconds) as board:
            provider=FPGALinear(assets,board,slots=a.expert_slots)
            expert_ids=[255,0,1,4,17,61,128,200]
            provider.begin_experts(0,expert_ids)
            prefixes=[f'block00.mlp.experts.{e}' for e in expert_ids]+['block00.mlp.shared_expert']
            rng=np.random.default_rng(17)
            for common in (True,False):
                inputs=rng.normal(0,.2,(9,2048)).astype(np.float16).astype(np.float32)
                inputs*=np.exp2(np.arange(9,dtype=np.float32)[:,None]-4)
                if common:inputs[:]=inputs[0]
                before=board.stats.copy();start=time.perf_counter();serial=[]
                for x,prefix in zip(inputs,prefixes):
                    gate,up=provider.group('qwen36_moe_gate_up',x,
                        [(prefix+'.gate_proj',2048,512),(prefix+'.up_proj',2048,512)])
                    serial.append(provider(prefix+'.down_proj',silu(gate)*up,512,2048))
                serial_s=time.perf_counter()-start;serial_stats=delta(board.stats,before)
                before=board.stats.copy();start=time.perf_counter()
                batch=provider.expert_batch(inputs[0] if common else inputs,prefixes,common_input=common)
                batch_s=time.perf_counter()-start;batch_stats=delta(board.stats,before)
                expected=np.stack(serial)
                report['checks'].append({'test':'experts','common_input':common,
                    'exact':bool(np.array_equal(expected,batch)),
                    'max_abs':float(np.max(np.abs(expected-batch))),
                    'serial_s':serial_s,'batch_s':batch_s,'serial_stats':serial_stats,'batch_stats':batch_stats})
            if not a.micro_only:
                model=Decoder(assets,provider,[0,1,2,3])
                for token in (108386,3837):serial_hidden=model.step_hidden(token)
                serial_states={l:model.mixers[l].state.copy() for l in (0,1,2)}
                serial_routes=dict(model.last_routes)
                serial_follow=model.step_hidden(3709)
                model.reset();model.moe_backend='batch';model.moe_prefill_groups=a.prefill_groups
                batch_hidden=model.prefill([108386,3837])
                batch_states={l:model.mixers[l].state.copy() for l in (0,1,2)}
                batch_routes=dict(model.last_routes)
                batch_follow=model.step_hidden(3709)
                report['checks'].append({'test':'four_layer_grouped_prefill_and_follow',
                    'exact':bool(np.array_equal(serial_hidden,batch_hidden) and np.array_equal(serial_follow,batch_follow)
                        and all(np.array_equal(serial_states[l],batch_states[l]) for l in (0,1,2))
                        and serial_routes==batch_routes),
                    'prefill_max_abs':float(np.max(np.abs(serial_hidden-batch_hidden))),
                    'follow_max_abs':float(np.max(np.abs(serial_follow-batch_follow)))})
                model.close();model=None
            provider.close();provider=None
        report['status']='PASS' if all(c['exact'] for c in report['checks']) else 'FAIL'
    except BaseException as exc:
        report['status']='ERROR';report['error']=str(exc)
        raise
    finally:
        if model:model.close()
        if provider:provider.close()
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    if report['status']!='PASS':raise SystemExit(1)

if __name__=='__main__':main()
