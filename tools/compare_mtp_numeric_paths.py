# Created by hanjunyi
"""Decisive numeric-path isolation for MTP acceptance (pure CPU, no FPGA).

The quantization server's quant-mtp mode uses GPTQ INT4 weights dequantized
into FP GEMM (pseudo-quantized execution). The FPGA Demo uses the same INT4
values through hardware MVM/FP16 reduction. This tool runs the *entire* target
model and MTP head on CPU FP32 dequantized GEMM, i.e. the server's numeric
path, with the same local quantized assets and prompts, and reports acceptance.
Diagnostic only: no FPGA access, no default change, no threshold relaxation.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.linear import CPULinear
from runtime.model import Decoder
from runtime.mtp_assets import MTPAssets
from runtime.mtp import MTPPredictor
from runtime.mtp_cpu import CPUMTPHead
from runtime.speculative import SpeculativeDecoder, EOS
from transformers import AutoTokenizer

PROMPTS = ['你好，请用一句话介绍自己。', '请用一句话介绍北京。', '请解释一下什么是人工智能。']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--tokens', type=int, default=8)
    p.add_argument('--steps', type=int, default=2)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    assets = Assets(); mtp_assets = MTPAssets(assets)
    tokenizer = AutoTokenizer.from_pretrained(str(assets.tokenizer), local_files_only=True)
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'steps': args.steps,
              'scope': 'CPU FP32 dequantized GEMM numeric path (server-like)', 'cases': []}
    total = {'draft_tokens': 0, 'accepted_tokens': 0, 'rounds': 0,
             'drafts_by_rank': [0] * 8, 'accepted_by_rank': [0] * 8}
    for index, prompt in enumerate(PROMPTS):
        target = Decoder(assets, CPULinear(assets), gdn_backend='numpy', moe_backend='serial')
        drafter = MTPPredictor(mtp_assets, CPUMTPHead(mtp_assets, target))
        ids = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                            tokenize=True, add_generation_prompt=True,
                                            enable_thinking=False, return_dict=False)
        if hasattr(ids, 'keys'): ids = ids['input_ids']
        ids = [int(t) for t in ids]
        rows = target.prefill(ids, return_all=True)
        engine = SpeculativeDecoder(target, drafter, ids, rows, steps=args.steps,
                                   verify='serial', adaptive=False)
        out = [engine.first()]
        while len(out) < args.tokens and out[-1] not in EOS:
            emitted = engine.round(args.tokens - len(out))
            if not emitted: break
            out.extend(emitted)
        stats = engine.report()
        report['cases'].append({'prompt': index, 'tokens': len(out), **stats})
        for key in ('draft_tokens', 'accepted_tokens', 'rounds'):
            total[key] += stats[key]
        for rank in range(8):
            total['drafts_by_rank'][rank] += stats['drafts_by_rank'][rank]
            total['accepted_by_rank'][rank] += stats['accepted_by_rank'][rank]
        print(json.dumps({'prompt': index, 'drafts': stats['draft_tokens'],
                          'accepted': stats['accepted_tokens'], 'rate': stats['acceptance_rate'],
                          'per_rank': stats['per_rank_acceptance']}), flush=True)
    rate = total['accepted_tokens'] / total['draft_tokens'] if total['draft_tokens'] else None
    report['total'] = total
    report['total']['acceptance_rate'] = rate
    report['total']['per_rank_acceptance'] = [a / d if d else None for a, d in
                                               zip(total['accepted_by_rank'], total['drafts_by_rank'])]
    report['total']['mean_acceptance_length'] = 1 + args.steps * (rate or 0.)
    report['status'] = 'DIAGNOSTIC'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'acceptance_rate': rate,
                      'per_rank_acceptance': report['total']['per_rank_acceptance'],
                      'mean_acceptance_length': report['total']['mean_acceptance_length']},
                     indent=2), flush=True)


if __name__ == '__main__':
    main()
