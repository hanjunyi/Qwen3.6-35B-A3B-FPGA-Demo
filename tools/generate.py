# Created by hanjunyi
"""Independent scheme-A chat, optimized MoE and explicit phase throughput."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.linear import CPULinear,FPGALinear
from runtime.model import Decoder
from runtime.fpga import FPGA
from runtime.host_policy import bind_cpu
from runtime.performance import format_phase


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--backend',choices=['cpu','fpga'],default='fpga')
    p.add_argument('--gdn-backend',choices=['numpy','cpp','c1','c1-fused','c-hybrid','c-full','c-hybrid-stage','c-full-stage'],default='numpy',help='GDN backend: default numpy(A), cpp CPU, C1 output experiments, c-hybrid device state, or c-full complete approximate NPU GDN')
    p.add_argument('--prompt',default='你好，请简单介绍你自己。')
    p.add_argument('--ids');p.add_argument('--max-new-tokens',type=int,default=8)
    p.add_argument('--expert-slots',type=int,default=24,
                   help='Complete routed expert cache slots PER LAYER; Top8 execution is unchanged')
    p.add_argument('--fpga-wait-seconds',type=float,default=0,
                   help='Wait up to this many seconds for another FPGA job (0: fail immediately)')
    p.add_argument('--cache-policy',choices=['lru','lfu','window_lfu','decay_lfu'],default='decay_lfu')
    p.add_argument('--cache-horizon',type=int,default=16)
    p.add_argument('--prefill-chunk',type=int,default=32)
    p.add_argument('--serial-prefill',action='store_true',help='Reference token-serial path instead of expert grouping')
    p.add_argument('--python-io',action='store_true',help='Diagnostic original Python DMA path')
    p.add_argument('--full-logits',action='store_true',help='Read all logits for diagnostics instead of native hardware argmax')
    p.add_argument('--moe-backend',choices=['serial','batch','device'],default='serial',
                   help='batch: exact CPU activation/coalesced DMA; device: experimental FP16 BN routing/device sum; serial: baseline')
    p.add_argument('--moe-prefill-groups',action='store_true',help='Coalesce tasks across simultaneously pinned experts; exact batch prefill only')
    p.add_argument('--fused-experts',action='store_true',help='Experimental NPU SiLU/mul/down expert chain; requires accuracy validation')
    p.add_argument('--debug-clear',action='store_true',help='Clear all outputs before execution (diagnostic only)')
    p.add_argument('--output',required=True)
    args=p.parse_args()
    if args.moe_backend in ('batch','device') and (args.backend!='fpga' or args.python_io or args.fused_experts):
        raise ValueError('Batch MoE requires FPGA native I/O; cannot combine with fused experts')
    if args.moe_prefill_groups and (args.moe_backend!='batch' or args.serial_prefill):
        raise ValueError('Cross-expert prefill groups require batch grouped prefill')
    if args.gdn_backend in ('c-hybrid','c-full','c-hybrid-stage','c-full-stage','c1-fused') and args.python_io:
        raise ValueError('Selected C device backend requires native I/O')
    if args.gdn_backend in ('c1','c1-fused','c-hybrid','c-full','c-hybrid-stage','c-full-stage') and args.backend!='fpga':raise ValueError('Device GDN backend requires FPGA')
    if args.fused_experts and (args.backend!='fpga' or args.python_io):
        raise ValueError('--fused-experts requires FPGA native I/O')
    if not 1<=args.max_new_tokens<=256 or not 1<=args.prefill_chunk<=128:raise ValueError('Invalid token/chunk limit')
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True);bind_cpu()
    if args.moe_backend=='device':
        print('EXPERIMENTAL MoE DEVICE: FP16 route BN and rank-ordered FP16 device sum; '
              'not exact batch arithmetic, prefill uses token-serial device semantics. No speed/accuracy promotion.',flush=True)
    if args.gdn_backend in ('c-full','c-full-stage'):
        print('EXPERIMENTAL FULL-C: all GDN arithmetic runs on NPU primitives, '
              'host only formats/scales/dispatches. FP16 state and piecewise gates; '
              'accuracy/performance require validation, no silent CPU fallback.',flush=True)
    if args.gdn_backend in ('c-hybrid','c-hybrid-stage'):
        print('EXPERIMENTAL C hybrid: NPU convolution/FP16 HBM recurrent state; '
              'CPU exact nonlinearities/norm. Not pure NPU and not a performance upgrade.',flush=True)
    if args.gdn_backend.startswith('c1'):
        print('EXPERIMENTAL C1: CPU FP32 recurrent state; NPU output gate only. '
              'Piecewise activation/epsilon correction may change routing; '
              'full scheme C and speed improvement are NOT validated.',flush=True)
    from transformers import AutoTokenizer
    assets=Assets();tokenizer=AutoTokenizer.from_pretrained(str(assets.tokenizer),local_files_only=True)
    ids=[int(x) for x in args.ids.split(',')] if args.ids else tokenizer.apply_chat_template(
        [{'role':'user','content':args.prompt}],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
    if hasattr(ids,'keys'):ids=ids['input_ids']
    ids=[int(t) for t in ids]
    if not ids or len(ids)+args.max_new_tokens>2048:raise ValueError('Context length outside capacity')
    report={'created_by':'hanjunyi','backend':args.backend,'gdn_backend':args.gdn_backend,
            'gdn_partition':{'numpy':'CPU FP32 GDN','cpp':'native CPU FP32 GDN',
                             'c1':'CPU state + approximate NPU output gate',
                             'c1-fused':'CPU state + approximate NPU output gate/out projection',
                             'c-hybrid':'NPU conv/state + exact CPU nonlinear/norm boundaries',
                             'c-full':'complete GDN arithmetic on NPU; host layout/scaling/dispatch with intermediate transfers',
                             'c-hybrid-stage':'stage-batched NPU recurrent state, exact CPU nonlinear/norm',
                             'c-full-stage':'stage-batched fullC; same approximate FP16 arithmetic, fewer starts'}[args.gdn_backend],
            'gdn_experimental':args.gdn_backend.startswith('c') and args.gdn_backend!='cpp',
            'prompt_ids':ids,'generated_ids':[],
            'cpu_affinity':sorted(os.sched_getaffinity(0)),'status':'RUNNING','steps':[],
            'speed_definition':'prefill=prompt decoder tokens/time; decode=feedback decoder+LM head+argmax, excludes first-token head and output I/O',
            'grouped_prefill':not args.serial_prefill and args.moe_backend!='device',
            'moe_prefill_groups':args.moe_prefill_groups,'moe_experimental':args.moe_backend=='device'}
    board=None;provider=None;request=time.perf_counter()
    try:
        setup=time.perf_counter()
        if args.backend=='fpga':
            board=FPGA(native_io=not args.python_io,debug_clear=args.debug_clear,wait_seconds=args.fpga_wait_seconds);provider=FPGALinear(assets,board,args.expert_slots,args.cache_policy,args.cache_horizon,c1_fused=args.gdn_backend=='c1-fused')
            report['optimization']={'native_io':not args.python_io,'debug_clear':args.debug_clear,
                                    'hardware_argmax':not args.python_io and not args.full_logits,
                                    'fused_experts':args.fused_experts,'moe_backend':args.moe_backend}
            print(f'HBM CACHE: {args.expert_slots}/{provider.max_slots} slots/layer, policy={args.cache_policy}, shared experts resident',flush=True)
            report['hbm_layout']=provider.layout
        else:provider=CPULinear(assets)
        model=Decoder(assets,provider,fused_experts=args.fused_experts,gdn_backend=args.gdn_backend,moe_backend=args.moe_backend,moe_prefill_groups=args.moe_prefill_groups)
        if args.gdn_backend in ('c-full','c-hybrid','c-full-stage','c-hybrid-stage'):
            report['gdn_state_layout']={'base':0x0f000000,'layer_stride':0x42000,'layers':40,
                                        'heads':32,'banks':2,'dtype':'FP16','state_scale':1024.,
                                        'query_scale':16.,'constant_epsilon_channel':args.gdn_backend in ('c-full','c-full-stage')}
        report['setup_s']=time.perf_counter()-setup
        print(f'SETUP: {report["setup_s"]:.3f} s (resident/shared weights and cache preparation)',flush=True)
        prefill=time.perf_counter();done=0
        for first in range(0,len(ids),args.prefill_chunk):
            chunk=ids[first:first+args.prefill_chunk];tick=time.perf_counter()
            if board:provider.cache.phase='prefill';provider.cache.position=first
            if args.serial_prefill:
                for offset,t in enumerate(chunk):
                    if board:provider.cache.position=first+offset
                    hidden=model.step_hidden(t)
            else:hidden=model.prefill(chunk)
            elapsed=time.perf_counter()-tick;done+=len(chunk)
            print(f'PREFILL {done}/{len(ids)}: {elapsed:.3f} s, {len(chunk)/elapsed:.3f} tokens/s',flush=True)
        report['prefill_s']=time.perf_counter()-prefill
        report['prefill_tokens_per_s']=len(ids)/report['prefill_s']
        print(format_phase('PREFILL TOTAL',len(ids),report['prefill_s']),flush=True)
        decode_times=[]
        for step in range(args.max_new_tokens):
            tick=time.perf_counter()
            if step:
                if board:provider.cache.phase='decode';provider.cache.position=model.position
                hidden=model.step_hidden(report['generated_ids'][-1])
            if board and board.native_io and not args.full_logits:
                token,logits=model.lm_token(hidden,False)
            else:
                logits=model.lm_head(hidden);token=int(np.argmax(logits))
            elapsed=time.perf_counter()-tick
            if step:decode_times.append(elapsed)
            else:report['first_token_head_s']=elapsed;report['ttft_s']=time.perf_counter()-request
            report['generated_ids'].append(token)
            report['steps'].append({'step':step,'id':token,'seconds':elapsed,'tokens_per_s':1/elapsed,
                                    'top5':np.argsort(-logits)[:5].tolist() if logits is not None else None})
            report['text']=tokenizer.decode(report['generated_ids'],skip_special_tokens=True)
            if step:print(f'DECODE {step}: {elapsed:.3f} s/token, {1/elapsed:.3f} tokens/s; id={token}',flush=True)
            else:print(f'FIRST TOKEN: head={elapsed:.3f} s, TTFT={report["ttft_s"]:.3f} s; id={token}',flush=True)
            print(report['text'],flush=True)
            (output/'run.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
            if token in {248044,248046}:break
        report['decode_tokens']=len(decode_times);report['decode_s']=sum(decode_times)
        report['decode_tokens_per_s']=len(decode_times)/sum(decode_times) if decode_times else None
        decode_summary=format_phase('DECODE TOTAL',len(decode_times),sum(decode_times))
        print(decode_summary,flush=True)
        (output/'PERFORMANCE.txt').write_text('Created by hanjunyi\n'+
            format_phase('PREFILL TOTAL',len(ids),report['prefill_s'])+'\n'+decode_summary+'\n'+
            f'SETUP: {report["setup_s"]:.3f} s\nTTFT: {report["ttft_s"]:.3f} s\n')
        report['status']='COMPLETED';report['linear_stats']=provider.stats;report['model_stats']=model.stats
        if board:
            report['board_stats']=board.stats;report['expert_cache_stats']=provider.cache.stats;report['expert_store_stats']=provider.cache.store.stats
            (output/'expert_cache.json').write_text(json.dumps({'created_by':'hanjunyi','events':provider.cache.events},indent=2)+'\n')
        (output/'OUTPUT.txt').write_text('Created by hanjunyi\n'+report['text']+'\n')
    except BaseException as exc:report['status']='ERROR';report['error']=str(exc);raise
    finally:
        report['wall_s']=time.perf_counter()-request
        (output/'run.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
        if 'model' in locals():model.close()
        if provider:provider.close()
        if board:board.close()

if __name__=='__main__':
    from runtime.fpga_lock import FPGAInUseError
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc),file=sys.stderr,flush=True)
        raise SystemExit(2)
