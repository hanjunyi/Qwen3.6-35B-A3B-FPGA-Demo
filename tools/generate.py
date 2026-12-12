# Created by hanjunyi
"""Independent scheme-A chat, optimized MoE and explicit phase throughput."""
import argparse
import hashlib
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
    p.add_argument('--ln-cpu-layers',type=int,default=None,
                   help='QWEN3_LN_CPU_LAYERS: -1 (default/env) = all LN on NPU; N>=0 keeps decoder layers 0..N LN on CPU')
    p.add_argument('--fa-resident',action=argparse.BooleanOptionalAction,default=False,
                   help='30b-style resident full-attention chain: generated FA core + gate/scale + o_proj in one native entry (experimental)')
    p.add_argument('--moe-resident-prefill',action=argparse.BooleanOptionalAction,default=False,
                   help='Diagnostic: also route prefill multi-token expert batches through the resident chain (default off: measured slower due to 7 starts/item)')
    p.add_argument('--moe-resident-fast',action=argparse.BooleanOptionalAction,default=False,
                   help='Diagnostic: build resident MoE BN/scale planes and graph bindings in C++ HAL instead of Python')
    p.add_argument('--moe-resident-reuse',action=argparse.BooleanOptionalAction,default=True,
                   help='7-step decode expert chain reuses the router graph device-resident feature (compiler-derived address, default on; --no-moe-resident-reuse restores the duplicate feature upload)')
    p.add_argument('--moe-resident-chain',action=argparse.BooleanOptionalAction,default=True,
                   help='30b-style fused expert chain: generated 7-step header owns gate/up MVM, ACT, MUL, scale EW, down MVM; intermediates stay in HBM (default on; --no-moe-resident-chain restores the exact host-activation batch path)')
    p.add_argument('--moe-npu-act',action=argparse.BooleanOptionalAction,default=False,
                   help='NPU SiLU(gate)*up graph (30b ops->act/elem_mul analogue); default: exact CPU SiLU')
    p.add_argument('--moe-npu-merge',action=argparse.BooleanOptionalAction,default=False,
                   help='NPU residual/gate merge graph (default: host sigmoid/mul/add)')
    p.add_argument('--fa-npu-offload',action=argparse.BooleanOptionalAction,default=False,
                   help='NPU Q/K RMSNorm, partial-RoPE64 and sigmoid output gate (default: host precision path)')
    p.add_argument('--attention-backend',choices=['cpu','device'],default='device',
                   help='cpu: numpy FullAttention (default); device: experimental generated NPU attention graph')
    p.add_argument('--gdn-backend',choices=['numpy','cpp','c1','c1-fused','c-hybrid','c-full','c-hybrid-stage','c-full-stage','c-k-narrow','c-k-multihead'],default='cpp',help='GDN backend: default cpp (C++ FP32 GDN), numpy, C1/C-family experiments, staged C, or experimental K-narrow staged C')
    p.add_argument('--prompt',default='你好，请简单介绍你自己。')
    p.add_argument('--ids');p.add_argument('--max-new-tokens',type=int,default=8)
    p.add_argument('--expert-slots',type=int,default=24,
                   help='Complete routed expert cache slots PER LAYER; Top8 execution is unchanged')
    p.add_argument('--fpga-wait-seconds',type=float,default=0,
                   help='Wait up to this many seconds for another FPGA job (0: fail immediately)')
    p.add_argument('--cache-policy',choices=['lru','lfu','window_lfu','decay_lfu'],default='decay_lfu')
    p.add_argument('--expert-cache-pool',default=None,
                   help='Optional per-layer expert slot plan JSON (same total HBM budget; default: uniform slots)')
    p.add_argument('--expert-cache-verify-limit',type=int,default=0,
                   help='Diagnostic: read back and verify the first N loaded cache slot sets (30b-style; default0 off)')
    p.add_argument('--cache-horizon',type=int,default=16)
    p.add_argument('--prefill-chunk',type=int,default=32)
    p.add_argument('--serial-prefill',action='store_true',help='Reference token-serial path instead of expert grouping')
    p.add_argument('--python-io',action='store_true',help='Diagnostic original Python DMA path')
    p.add_argument('--full-logits',action='store_true',help='Read all logits for diagnostics instead of native hardware argmax')
    p.add_argument('--moe-backend',choices=['serial','batch','device'],default='serial',
                   help='batch: exact CPU activation/coalesced DMA; device: experimental FP16 BN routing/device sum; serial: baseline')
    p.add_argument('--moe-prefill-groups',action='store_true',help='Coalesce tasks across simultaneously pinned experts; exact batch prefill only')
    p.add_argument('--fused-experts',action='store_true',help='Experimental NPU SiLU/mul/down expert chain; requires accuracy validation')
    p.add_argument('--mtp',action=argparse.BooleanOptionalAction,default=True,
                   help='Enable verified MTP drafts (default on); --no-mtp keeps ordinary greedy')
    p.add_argument('--mtp-steps',type=int,default=2,help='Draft tokens per round,1..8 (default2)')
    p.add_argument('--mtp-cpu-chain',action=argparse.BooleanOptionalAction,default=False,
                   help='Diagnostic: CPU FP32 dequantized GEMM for the whole main+MTP numeric path (server-like); requires --backend cpu and --mtp')
    p.add_argument('--mtp-adaptive-steps',action=argparse.BooleanOptionalAction,default=False,
                   help='Diagnostic: shrink/grow the MTP draft window after rejections/accepts (default off: fixed --mtp-steps)')
    p.add_argument('--mtp-verify',choices=['serial','batch'],default='serial',
                   help='serial preserves main greedy decisions; batch multirow LMhead is experimental')
    p.add_argument('--gdn-kn-witness',action='store_true',help='Enable warm K-padding readback audit for c-k-narrow')
    p.add_argument('--gdn-kn-expand-burst',action='store_true',
                   help='Diagnostic: expand coalesced F2W CSR burst into 16x CSB_Write; K-narrow only')
    p.add_argument('--gdn-kn-expand-mvm-burst',action='store_true',
                   help='Diagnostic: expand coalesced MVM CSR burst into 33x CSB_Write; K-narrow only')
    p.add_argument('--gdn-zero-narrow-off',action='store_true',
                   help='Diagnostic: disable session zero padding and narrow feature port transfers')
    p.add_argument('--debug-clear',action='store_true',help='Clear all outputs before execution (diagnostic only)')
    p.add_argument('--output',required=True)
    args=p.parse_args()
    if not 1<=args.mtp_steps<=8:raise ValueError('--mtp-steps must be1..8')
    from runtime.ln import parse_ln_cpu_layers
    ln_cpu_layers=parse_ln_cpu_layers(args.ln_cpu_layers)
    if args.attention_backend=='device' and (args.backend!='fpga' or args.python_io):
        raise ValueError('NPU attention requires FPGA native I/O')
    if args.moe_npu_act and (args.backend!='fpga' or args.python_io or args.moe_backend=='serial'):
        raise ValueError('--moe-npu-act requires FPGA native I/O and a batch/device MoE backend')
    if args.moe_npu_act:
        from runtime.moe_act import verify_moe_act_manifest
        verify_moe_act_manifest()
        print('MoE NPU ACT/MUL: EXPERIMENTAL 16-segment ACT table; default CPU SiLU unchanged',flush=True)
    if args.moe_npu_merge and (args.backend!='fpga' or args.python_io):
        raise ValueError('--moe-npu-merge requires FPGA native I/O')
    if args.moe_npu_merge:
        from runtime.moe_merge import verify_moe_merge_manifest
        verify_moe_merge_manifest()
        print('MoE NPU merge: EXPERIMENTAL sigmoid/residual path; default host merge unchanged',flush=True)
    if args.fa_npu_offload:
        if args.attention_backend!='device':
            raise ValueError('--fa-npu-offload requires --attention-backend device')
        from runtime.fa_offload import verify_fa_offload_manifest
        verify_fa_offload_manifest()
        print('FA NPU arithmetic offload: EXPERIMENTAL (norm/rope/gate on generated graphs); '
              'default host precision path unchanged',flush=True)
    if (args.gdn_kn_expand_burst or args.gdn_kn_expand_mvm_burst) and args.gdn_backend not in ('c-k-narrow','c-k-multihead'):
        raise ValueError('--gdn-kn-expand-*-burst requires a K-narrow GDN backend')
    if args.gdn_backend in ('c-k-narrow','c-k-multihead'):
        if args.mtp:raise ValueError(args.gdn_backend+' first integration requires --no-mtp')
        if args.backend!='fpga' or args.python_io:raise ValueError(args.gdn_backend+' requires FPGA native I/O')
        if args.moe_backend=='device' or args.fused_experts:
            raise ValueError(args.gdn_backend+' with approximate fused/device MoE is not validated')
        from runtime.gdn_kn import verify_kn_manifest
        verify_kn_manifest()
        if args.gdn_backend=='c-k-multihead':
            from runtime.gdn_km import verify_km_manifest
            verify_km_manifest()
    if args.mtp and (args.fused_experts or args.moe_backend=='device'):
        raise ValueError('MTP with approximate fused/device MoE is not validated; use serial/batch MoE or --no-mtp')
    if args.mtp and args.full_logits:
        raise ValueError('MTP full-logits diagnostic not supported; use --no-mtp for full logits')
    if args.mtp and not args.mtp_cpu_chain and (args.backend!='fpga' or args.python_io):
        raise ValueError('MTP requires FPGA native I/O; use --no-mtp for CPU/Python-I/O or --mtp-cpu-chain for the CPU numeric path')
    if args.mtp_cpu_chain:
        if not args.mtp or args.backend!='cpu' or args.python_io:
            raise ValueError('--mtp-cpu-chain requires --backend cpu with MTP enabled')
        if args.attention_backend!='cpu' or args.moe_backend!='serial' or args.gdn_backend!='numpy':
            raise ValueError('--mtp-cpu-chain requires --attention-backend cpu, --moe-backend serial and --gdn-backend numpy')
        print('DIAGNOSTIC MTP CPU CHAIN: CPU FP32 dequantized GEMM for main+MTP (no FPGA); speed is not comparable with the NPU path',flush=True)
    if args.mtp and args.gdn_backend not in ('numpy','cpp','c-full-stage'):
        raise ValueError('MTP GDN combination not validated; select numpy/cpp/c-full-stage or use --no-mtp')
    if args.moe_backend in ('batch','device') and (args.backend!='fpga' or args.python_io or args.fused_experts):
        raise ValueError('Batch MoE requires FPGA native I/O; cannot combine with fused experts')
    if args.moe_prefill_groups and (args.moe_backend!='batch' or args.serial_prefill):
        raise ValueError('Cross-expert prefill groups require batch grouped prefill')
    if args.gdn_backend in ('c-hybrid','c-full','c-hybrid-stage','c-full-stage','c-k-narrow','c-k-multihead','c1-fused') and args.python_io:
        raise ValueError('Selected C device backend requires native I/O')
    if args.gdn_backend in ('c1','c1-fused','c-hybrid','c-full','c-hybrid-stage','c-full-stage','c-k-narrow','c-k-multihead') and args.backend!='fpga':raise ValueError('Device GDN backend requires FPGA')
    if args.fused_experts and (args.backend!='fpga' or args.python_io):
        raise ValueError('--fused-experts requires FPGA native I/O')
    if not 1<=args.max_new_tokens<=256 or not 1<=args.prefill_chunk<=128:raise ValueError('Invalid token/chunk limit')
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    # The CPU numeric-path diagnostic benefits from multiple BLAS threads;
    # NPU paths keep the single-core affinity that avoids scheduler noise.
    if not args.mtp_cpu_chain:bind_cpu()
    else:print('MTP CPU CHAIN: affinity inherited (set OPENBLAS_NUM_THREADS>1 for FP32 GEMM)',flush=True)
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
    if args.attention_backend=='device':
        print('EXPERIMENTAL NPU ATTENTION: generated q36_fa_full graph with host '
              'LN/RoPE/output-gate precision path (QWEN3_LN_CPU_LAYERS analogue). '
              'First-token exact; cumulative KV-cache exactness still pending '
              '30b-style per-slot address plans. Use --attention-backend cpu to compare.',flush=True)
    if args.gdn_backend in ('c-k-narrow','c-k-multihead'):
        print('RESEARCH K-NARROW: architecture-aligned cold/warm GDN control transport; '
              'not a bit-exact engineering5 port, not production promoted.',flush=True)
        if args.gdn_backend=='c-k-multihead':
            print('EXPERIMENTAL MULTI-HEAD: one F2W graph for prediction/query; '
                  'outer product remains per-head; no silent fallback.',flush=True)
    from transformers import AutoTokenizer
    assets=Assets()
    if args.mtp:
        from runtime.mtp_assets import MTPAssets
        mtp_assets=MTPAssets(assets)
    else:mtp_assets=None
    tokenizer=AutoTokenizer.from_pretrained(str(assets.tokenizer),local_files_only=True)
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
                             'c-full-stage':'stage-batched fullC; same approximate FP16 arithmetic, fewer starts',
                             'c-k-narrow':'K-narrow staged fullC; cold zero padding and warm one-port K-column transport',
                             'c-k-multihead':'experimental multi-head prediction/query with K-narrow control transport'}[args.gdn_backend],
            'gdn_experimental':args.gdn_backend.startswith('c') and args.gdn_backend!='cpp',
            'prompt_ids':ids,'generated_ids':[],
            'cpu_affinity':sorted(os.sched_getaffinity(0)),'status':'RUNNING','steps':[],
            'speed_definition':('prefill=prompt target decoder tokens/time; MTP prefill sync separate; decode=verified feedback tokens/(draft+verify+rollback+sync+checkpoint walltime), excludes first-token head/output I/O' if args.mtp else
                                'prefill=prompt decoder tokens/time; decode=feedback decoder+LM head+argmax, excludes first-token head and output I/O'),
            'grouped_prefill':not args.serial_prefill and args.moe_backend!='device',
            'moe_prefill_groups':args.moe_prefill_groups,'moe_experimental':args.moe_backend=='device'}
    board=None;provider=None;draft_model=None;request=time.perf_counter()
    report['mtp']={'enabled':args.mtp,'draft_steps':args.mtp_steps,'verification':args.mtp_verify,
                   'cpu_chain':args.mtp_cpu_chain}
    try:
        setup=time.perf_counter()
        if args.backend=='fpga':
            board=FPGA(native_io=not args.python_io,debug_clear=args.debug_clear,wait_seconds=args.fpga_wait_seconds)
            board.set_zero_narrow(not args.gdn_zero_narrow_off)
            if args.gdn_zero_narrow_off:
                print('DIAGNOSTIC: session zero padding / narrow feature ports disabled',flush=True)
            if args.gdn_backend in ('c-k-narrow','c-k-multihead'):
                board.set_kn_witness(args.gdn_kn_witness)
                board.set_csb_burst(not args.gdn_kn_expand_burst)
                board.set_mvm_burst(not args.gdn_kn_expand_mvm_burst)
                if args.gdn_kn_expand_burst:
                    print('DIAGNOSTIC: F2W CSR burst expanded to per-register CSB_Write',flush=True)
                if args.gdn_kn_expand_mvm_burst:
                    print('DIAGNOSTIC: MVM CSR burst expanded to 33x CSB_Write',flush=True)
            pool=None
            if args.expert_cache_pool:
                plan=json.loads(Path(args.expert_cache_pool).read_text())
                if plan.get('schema')!='q36-expert-pool-v1':raise ValueError('Unsupported expert pool plan')
                pool=[int(x) for x in plan['slots']]
                if len(pool)!=40:raise ValueError('Expert pool plan must cover 40 layers')
            provider=FPGALinear(assets,board,args.expert_slots,args.cache_policy,args.cache_horizon,c1_fused=args.gdn_backend=='c1-fused',mtp_assets=mtp_assets,npu_act=args.moe_npu_act,pool=pool,resident_chain=args.moe_resident_chain,resident_prefill=args.moe_resident_prefill,
                                  resident_reuse=args.moe_resident_reuse,
                                  resident_fast=args.moe_resident_fast)
            if not 0<=args.expert_cache_verify_limit<=1000:raise ValueError('--expert-cache-verify-limit must be0..1000')
            provider.cache.verify_limit=args.expert_cache_verify_limit
            report['optimization']={'native_io':not args.python_io,'debug_clear':args.debug_clear,
                                    'hardware_argmax':not args.python_io and not args.full_logits,
                                    'fused_experts':args.fused_experts,'moe_backend':args.moe_backend,
                                    'start_fence':'posted_write_readback',
                                    'zero_narrow':not args.gdn_zero_narrow_off,
                                    'mvm_csr_burst':not args.gdn_kn_expand_mvm_burst,
                                    'control_device':board.control_device,
                                    'attention_backend':args.attention_backend,
                                    'fa_npu_offload':args.fa_npu_offload,
                                    'fa_resident':args.fa_resident,
                                    'moe_npu_merge':args.moe_npu_merge,
                                    'moe_npu_act':args.moe_npu_act,
                                    'moe_resident_chain':args.moe_resident_chain,
                                    'moe_resident_prefill':args.moe_resident_prefill,
                                    'moe_resident_reuse':args.moe_resident_reuse,
                                    'moe_resident_fast':args.moe_resident_fast,
                                    'ln_cpu_layers':ln_cpu_layers,
                                    'gdn_backend':args.gdn_backend,
                                    'gdn_kn_witness':args.gdn_kn_witness,
                                    'expert_slots':args.expert_slots,
                                    'expert_cache_verify_limit':args.expert_cache_verify_limit,
                                    'expert_cache_pool':args.expert_cache_pool,
                                    'prefill_chunk':args.prefill_chunk,
                                    'mtp':args.mtp}
            print(f'HBM CACHE: {args.expert_slots}/{provider.max_slots} slots/layer, policy={args.cache_policy}, shared experts resident',flush=True)
            report['hbm_layout']=provider.layout
        else:provider=CPULinear(assets)
        model=Decoder(assets,provider,fused_experts=args.fused_experts,gdn_backend=args.gdn_backend,moe_backend=args.moe_backend,moe_prefill_groups=args.moe_prefill_groups,attention_backend=args.attention_backend,ln_cpu_layers=ln_cpu_layers,fa_offload=args.fa_npu_offload,moe_merge=args.moe_npu_merge,fa_resident=args.fa_resident)
        if args.gdn_backend in ('c-full','c-hybrid','c-full-stage','c-hybrid-stage','c-k-narrow','c-k-multihead'):
            report['gdn_state_layout']={'base':0x0f000000,'layer_stride':0x42000,'layers':40,
                                        'heads':32,'banks':2,'dtype':'FP16','state_scale':1024.,
                                        'query_scale':16.,'constant_epsilon_channel':args.gdn_backend in ('c-full','c-full-stage','c-k-narrow','c-k-multihead')}
        if args.gdn_backend in ('c-k-narrow','c-k-multihead'):
            manifest_path=Path(__file__).resolve().parents[1]/'generated_gdn_kn/manifest_gdn_kn.json'
            report['gdn_kn']={'manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                'architecture_alignment':True,'bit_exact_engineering5_port':False,
                'zero_model_dma_claim':False,'production_promoted':False,
                'warm_from':1,'active_ports':8,'k_carrying_ports':1,
                'warm_witness_enabled':args.gdn_kn_witness,
                'csr_burst_expanded':args.gdn_kn_expand_burst,
                'multihead_prediction_query':args.gdn_backend=='c-k-multihead'}
        if args.mtp:
            from runtime.mtp import MTPPredictor
            if args.mtp_cpu_chain:
                from runtime.mtp_cpu import CPUMTPHead
                draft_model=MTPPredictor(mtp_assets,CPUMTPHead(mtp_assets,model))
            else:
                from runtime.mtp_assets import MTPFPGALinear
                draft_model=MTPPredictor(mtp_assets,MTPFPGALinear(mtp_assets,provider))
        report['setup_s']=time.perf_counter()-setup
        print(f'SETUP: {report["setup_s"]:.3f} s (resident/shared/MTP weights and cache preparation)',flush=True)
        prefill=time.perf_counter();done=0;prompt_rows=[]
        for first in range(0,len(ids),args.prefill_chunk):
            chunk=ids[first:first+args.prefill_chunk];tick=time.perf_counter()
            if board:provider.cache.phase='prefill';provider.cache.position=first
            if args.serial_prefill:
                for offset,t in enumerate(chunk):
                    if board:provider.cache.position=first+offset
                    hidden=model.step_hidden(t)
                    if args.mtp:prompt_rows.append(hidden.copy())
            else:
                values=model.prefill(chunk,return_all=args.mtp)
                if args.mtp:prompt_rows.extend(values);hidden=values[-1]
                else:hidden=values
            elapsed=time.perf_counter()-tick;done+=len(chunk)
            print(f'PREFILL {done}/{len(ids)}: {elapsed:.3f} s, {len(chunk)/elapsed:.3f} tokens/s',flush=True)
        report['prefill_s']=time.perf_counter()-prefill
        report['prefill_tokens_per_s']=len(ids)/report['prefill_s']
        print(format_phase('PREFILL TOTAL',len(ids),report['prefill_s']),flush=True)
        if args.mtp:
            from runtime.speculative import SpeculativeDecoder
            t=time.perf_counter()
            speculation=SpeculativeDecoder(model,draft_model,ids,np.stack(prompt_rows),args.mtp_steps,args.mtp_verify,args.mtp_adaptive_steps)
            report['mtp_prefill_sync_s']=time.perf_counter()-t
            tick=time.perf_counter();token=speculation.first()
            report['first_token_head_s']=time.perf_counter()-tick;report['ttft_s']=time.perf_counter()-request
            report['generated_ids'].append(token);decode_times=[];feedback_tokens=0
            print(f'FIRST TOKEN: head={report["first_token_head_s"]:.3f}s, TTFT={report["ttft_s"]:.3f}s; id={token}',flush=True)
            print(tokenizer.decode(report['generated_ids'],skip_special_tokens=True),flush=True)
            while len(report['generated_ids'])<args.max_new_tokens and report['generated_ids'][-1] not in {248044,248046}:
                tick=time.perf_counter();emitted=speculation.round(args.max_new_tokens-len(report['generated_ids']))
                elapsed=time.perf_counter()-tick
                if not emitted:break
                report['generated_ids'].extend(emitted);decode_times.append(elapsed);feedback_tokens+=len(emitted)
                report['text']=tokenizer.decode(report['generated_ids'],skip_special_tokens=True)
                report['steps'].append({'mtp_round':speculation.stats['rounds'],'ids':emitted,'seconds':elapsed})
                report['mtp'].update(speculation.report())
                print(f'MTP ROUND: {len(emitted)} verified tokens, {elapsed:.3f}s, {len(emitted)/elapsed:.3f} tokens/s',flush=True)
                print(report['text'],flush=True)
                (output/'run.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
            report['text']=tokenizer.decode(report['generated_ids'],skip_special_tokens=True)
            report['mtp'].update(speculation.report())
            report['decode_tokens']=feedback_tokens;report['decode_s']=sum(decode_times)
            report['decode_tokens_per_s']=feedback_tokens/sum(decode_times) if decode_times else None
            report['status']='COMPLETED';report['model_stats']=model.stats;report['linear_stats']=provider.stats
            report['mtp_model_stats']=draft_model.stats
            report['mtp_linear_stats']=draft_model.linear.stats
            if board:
                report['board_stats']=board.stats
                report['expert_cache_stats']=provider.cache.stats;report['expert_store_stats']=provider.cache.store.stats
                report['mtp_expert_cache_stats']=draft_model.linear.cache.stats
                (output/'expert_cache.json').write_text(json.dumps({'created_by':'hanjunyi','events':provider.cache.events},indent=2)+'\n')
            summary=format_phase('DECODE TOTAL',feedback_tokens,sum(decode_times))
            print(summary,flush=True)
            m=report['mtp'];rate=m.get('acceptance_rate')
            acceptance=''
            if rate is not None:
                per='/'.join(f'{x*100:.1f}%' for x in m.get('per_rank_acceptance',[]) if x is not None)
                acceptance=(f'MTP ACCEPTANCE: {rate*100:.3f}% '
                            f'({m["accepted_tokens"]}/{m["draft_tokens"]} drafts), '
                            f'mean acceptance length {m.get("mean_acceptance_length",0):.3f}, '
                            f'per-rank {per or "-"}\n')
                print(acceptance.rstrip(),flush=True)
            (output/'PERFORMANCE.txt').write_text('Created by hanjunyi\n'+format_phase('PREFILL TOTAL',len(ids),report['prefill_s'])+'\n'+summary+'\n'+
                acceptance+f'SETUP: {report["setup_s"]:.3f}s\nMTP PREFILL SYNC: {report["mtp_prefill_sync_s"]:.3f}s\nTTFT: {report["ttft_s"]:.3f}s\n')
            (output/'OUTPUT.txt').write_text('Created by hanjunyi\n'+report['text']+'\n')
            return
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
        report['gdn_tickets']=model.ticket_report()
        if board:
            report['board_stats']=board.stats;report['expert_cache_stats']=provider.cache.stats;report['expert_store_stats']=provider.cache.store.stats
            report['io_breakdown']=board.io_breakdown()
            report['zero_padding']=board.zero_padding_stats()
            (output/'expert_cache.json').write_text(json.dumps({'created_by':'hanjunyi','events':provider.cache.events},indent=2)+'\n')
        if args.fa_npu_offload and model.offload is not None:
            report['fa_offload']={'calls_by_graph':dict(zip(
                ['qnorm','knorm','rope_q','rope_k','gate_mul'],model.offload.calls)),
                'rope_sin_sign':model.offload.sin_sign,
                'norm_weight_planes':len(model.offload.weights),
                'status':'RESEARCH_ONLY','production_promoted':False,
                'launches':int(board.lib.q36_launches(board.handle))}
        if args.gdn_backend in ('c-k-narrow','c-k-multihead') and board:
            report['gdn_kn'].update(board.kn_stats())
            report['gdn_kn']['launches']=int(board.lib.q36_launches(board.handle))
            report['gdn_kn']['csr_burst']=board.csr_stats()
            report['gdn_kn']['zero_padding']=board.zero_padding_stats()
            report['gdn_kn']['model_weight_dma']={'resident_bytes':provider.stats.get('resident_bytes',0),
                'expert_upload_bytes':provider.cache.stats.get('upload_bytes',0),
                'expert_read_bytes':provider.cache.store.stats.get('read_bytes',0)}
            report['gdn_kn']['tickets']=report['gdn_tickets']
            (output/'KN_REPORT.json').write_text(json.dumps({'created_by':'hanjunyi',**report['gdn_kn']},indent=2)+'\n')
        (output/'OUTPUT.txt').write_text('Created by hanjunyi\n'+report['text']+'\n')
    except BaseException as exc:report['status']='ERROR';report['error']=str(exc);raise
    finally:
        report['wall_s']=time.perf_counter()-request
        (output/'run.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
        if 'model' in locals():model.close()
        if draft_model:draft_model.close()
        if provider:provider.close()
        if board:board.close()

if __name__=='__main__':
    from runtime.fpga_lock import FPGAInUseError
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc),file=sys.stderr,flush=True)
        raise SystemExit(2)
