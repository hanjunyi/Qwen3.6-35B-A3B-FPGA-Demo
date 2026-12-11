# Created by hanjunyi
"""Large-sample isolation of the MTP layer's MVM backend (CPU vs FPGA).

One FPGA session, fixed INT4 main model, same prompts/weights/LM head. Only
the MTP block's projections switch: CPU FP32 dequantized GEMM vs NPU INT4 MVM.
This tests the proposal "run MTP MVM on CPU to raise acceptance". Diagnostic
only: shared lock finite wait, no kill, no default change.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.linear import FPGALinear, CPULinear
from runtime.model import Decoder
from runtime.fpga import FPGA
from runtime.mtp_assets import MTPAssets, MTPFPGALinear
from runtime.mtp import MTPPredictor
from runtime.speculative import SpeculativeDecoder, EOS
from runtime.fpga_lock import FPGAInUseError
from transformers import AutoTokenizer

PROMPTS = ['你好，请用一句话介绍自己。', '请用一句话介绍北京。', '请解释一下什么是人工智能。']


class CPUMTP(CPULinear):
    """FP32 dequantized MTP block; argmax still uses the FPGA main LM head."""
    def __init__(self, assets, main):
        super().__init__(assets)
        self.main = main

    def argmax(self, x, read_logits=False):
        return self.main.argmax(x, read_logits)


def total(cases):
    out = {'draft_tokens': 0, 'accepted_tokens': 0, 'rounds': 0,
           'drafts_by_rank': [0] * 8, 'accepted_by_rank': [0] * 8,
           'draft_s': 0., 'verify_s': 0., 'sync_s': 0.}
    for stats in cases:
        for key in ('draft_tokens', 'accepted_tokens', 'rounds'):
            out[key] += stats[key]
        for key in ('draft_s', 'verify_s', 'sync_s'):
            out[key] += stats[key]
        for rank in range(8):
            out['drafts_by_rank'][rank] += stats['drafts_by_rank'][rank]
            out['accepted_by_rank'][rank] += stats['accepted_by_rank'][rank]
    out['acceptance_rate'] = out['accepted_tokens'] / out['draft_tokens'] if out['draft_tokens'] else None
    out['per_rank_acceptance'] = [a / d if d else None for a, d in
                                  zip(out['accepted_by_rank'], out['drafts_by_rank'])]
    return out


def run_arm(model, drafter, ids_list, tokens, steps=2):
    cases = []
    for index, ids in enumerate(ids_list):
        model.reset(); drafter.restore(0)
        rows = model.prefill(ids, return_all=True)
        engine = SpeculativeDecoder(model, drafter, ids, rows, steps=steps,
                                   verify='serial', adaptive=False)
        out = [engine.first()]
        while len(out) < tokens and out[-1] not in EOS:
            emitted = engine.round(tokens - len(out))
            if not emitted: break
            out.extend(emitted)
        stats = engine.report()
        cases.append({'prompt': index, 'ids': out, **stats})
        print(json.dumps({'prompt': index, 'drafts': stats['draft_tokens'],
                          'accepted': stats['accepted_tokens'], 'rate': stats['acceptance_rate']}), flush=True)
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--tokens', type=int, default=16)
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING',
              'scope': 'fixed INT4 main model; CPU vs FPGA MTP MVM only',
              'tokens_per_prompt': args.tokens}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            assets = Assets(); mtp = MTPAssets(assets)
            provider = FPGALinear(assets, board, slots=85, mtp_assets=mtp)
            model = Decoder(assets, provider, gdn_backend='numpy', moe_backend='batch',
                            moe_prefill_groups=True)
            tokenizer = AutoTokenizer.from_pretrained(str(assets.tokenizer), local_files_only=True)
            ids_list = []
            for text in PROMPTS:
                ids = tokenizer.apply_chat_template([{'role': 'user', 'content': text}],
                                                    tokenize=True, add_generation_prompt=True,
                                                    enable_thinking=False, return_dict=False)
                if hasattr(ids, 'keys'): ids = ids['input_ids']
                ids_list.append([int(t) for t in ids])
            fpga_draft = MTPPredictor(mtp, MTPFPGALinear(mtp, provider))
            cpu_draft = MTPPredictor(mtp, CPUMTP(mtp, provider))
            try:
                report['fpga_cases'] = run_arm(model, fpga_draft, ids_list, args.tokens)
                report['cpu_cases'] = run_arm(model, cpu_draft, ids_list, args.tokens)
            finally:
                model.close(); fpga_draft.close(); cpu_draft.close(); provider.close()
    except BaseException as exc:
        report['status'] = 'ERROR'; report['error'] = str(exc); raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
    a, b = total(report['fpga_cases']), total(report['cpu_cases'])
    report['fpga_total'], report['cpu_total'] = a, b
    report['ids_equal_per_prompt'] = [x['ids'] == y['ids'] for x, y in
                                      zip(report['fpga_cases'], report['cpu_cases'])]
    report['status'] = 'DIAGNOSTIC'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'fpga': a['acceptance_rate'], 'cpu': b['acceptance_rate'],
                      'fpga_per_rank': a['per_rank_acceptance'][:2],
                      'cpu_per_rank': b['per_rank_acceptance'][:2],
                      'drafts': a['draft_tokens'],
                      'ids_equal': report['ids_equal_per_prompt'],
                      'fpga_draft_s': round(a['draft_s'], 3),
                      'cpu_draft_s': round(b['draft_s'], 3)}, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
