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
    p.add_argument('--prompt',default='你好，请简单介绍你自己。')
    p.add_argument('--ids');p.add_argument('--max-new-tokens',type=int,default=8)
    p.add_argument('--expert-slots',type=int,default=24)
    p.add_argument('--cache-policy',choices=['lru','lfu','window_lfu','decay_lfu'],default='decay_lfu')
    p.add_argument('--cache-horizon',type=int,default=16)
    p.add_argument('--prefill-chunk',type=int,default=32)
    p.add_argument('--serial-prefill',action='store_true',help='Reference token-serial path instead of expert grouping')
    p.add_argument('--output',required=True)
    args=p.parse_args()
    if not 1<=args.max_new_tokens<=256 or not 1<=args.prefill_chunk<=128:raise ValueError('Invalid token/chunk limit')
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True);bind_cpu()
    from transformers import AutoTokenizer
    assets=Assets();tokenizer=AutoTokenizer.from_pretrained(str(assets.tokenizer),local_files_only=True)
    ids=[int(x) for x in args.ids.split(',')] if args.ids else tokenizer.apply_chat_template(
        [{'role':'user','content':args.prompt}],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
    if hasattr(ids,'keys'):ids=ids['input_ids']
    ids=[int(t) for t in ids]
    if not ids or len(ids)+args.max_new_tokens>2048:raise ValueError('Context length outside capacity')
    report={'created_by':'hanjunyi','backend':args.backend,'prompt_ids':ids,'generated_ids':[],
            'cpu_affinity':sorted(os.sched_getaffinity(0)),'status':'RUNNING','steps':[],
            'speed_definition':'prefill=prompt decoder tokens/time; decode=feedback decoder+LM head+argmax, excludes first-token head and output I/O',
            'grouped_prefill':not args.serial_prefill}
    board=None;provider=None;request=time.perf_counter()
    try:
        setup=time.perf_counter()
        if args.backend=='fpga':
            board=FPGA();provider=FPGALinear(assets,board,args.expert_slots,args.cache_policy,args.cache_horizon)
            report['hbm_layout']=provider.layout
        else:provider=CPULinear(assets)
        model=Decoder(assets,provider);report['setup_s']=time.perf_counter()-setup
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
            logits=model.lm_head(hidden);token=int(np.argmax(logits));elapsed=time.perf_counter()-tick
            if step:decode_times.append(elapsed)
            else:report['first_token_head_s']=elapsed;report['ttft_s']=time.perf_counter()-request
            report['generated_ids'].append(token)
            report['steps'].append({'step':step,'id':token,'seconds':elapsed,'tokens_per_s':1/elapsed,
                                    'top5':np.argsort(-logits)[:5].tolist()})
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
        if provider:provider.close()
        if board:board.close()

if __name__=='__main__':main()
