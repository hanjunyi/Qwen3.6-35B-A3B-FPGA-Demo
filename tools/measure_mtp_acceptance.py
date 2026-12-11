# Created by hanjunyi
"""Large-sample MTP acceptance measured on one FPGA session.

Runs several pure-text prompts through SpeculativeDecoder and aggregates draft
/accept counts by rank, mean acceptance length and phase timing, so the Demo's
acceptance can be compared with the quantization server's report on a similar
sample size. Diagnostic only: shared lock finite wait, no kill, no default change.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.linear import FPGALinear
from runtime.model import Decoder
from runtime.mtp_assets import MTPAssets, MTPFPGALinear
from runtime.mtp import MTPPredictor
from runtime.speculative import SpeculativeDecoder, EOS
from transformers import AutoTokenizer
from runtime.fpga_lock import FPGAInUseError

PROMPTS = ['你好，请用一句话介绍自己。', '请用一句话介绍北京。', '请解释一下什么是人工智能。',
           '写一段关于春天的短文。', '请用简单的语言说明量子计算。']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--max-new-tokens', type=int, default=64)
    p.add_argument('--steps', type=int, default=2)
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'steps': args.steps,
              'scope': 'multi-prompt MTP acceptance (pure text, greedy)', 'cases': []}
    total = {'draft_tokens': 0, 'accepted_tokens': 0, 'rounds': 0, 'bonus_tokens': 0,
             'drafts_by_rank': [0] * 8, 'accepted_by_rank': [0] * 8}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            assets = Assets(); mtp_assets = MTPAssets(assets)
            provider = FPGALinear(assets, board, slots=85, mtp_assets=mtp_assets)
            model = Decoder(assets, provider, gdn_backend='numpy', moe_backend='batch',
                            moe_prefill_groups=True)
            drafter = MTPPredictor(mtp_assets, MTPFPGALinear(mtp_assets, provider))
            tokenizer = AutoTokenizer.from_pretrained(str(assets.tokenizer), local_files_only=True)
            try:
                for index, prompt in enumerate(PROMPTS):
                    ids = tokenizer.apply_chat_template(
                        [{'role': 'user', 'content': prompt}], tokenize=True,
                        add_generation_prompt=True, enable_thinking=False, return_dict=False)
                    if hasattr(ids, 'keys'): ids = ids['input_ids']
                    ids = [int(t) for t in ids]
                    model.reset(); drafter.restore(0)
                    rows = model.prefill(ids, return_all=True)
                    engine = SpeculativeDecoder(model, drafter, ids, rows,
                                               steps=args.steps, verify='serial')
                    out = [engine.first()]
                    while len(out) < args.max_new_tokens and out[-1] not in EOS:
                        emitted = engine.round(args.max_new_tokens - len(out))
                        if not emitted: break
                        out.extend(emitted)
                    s = engine.report()
                    case = {'prompt': index, 'tokens': len(out), **s}
                    report['cases'].append(case)
                    for key in ('draft_tokens', 'accepted_tokens', 'rounds', 'bonus_tokens'):
                        total[key] += s[key]
                    for rank in range(8):
                        total['drafts_by_rank'][rank] += s['drafts_by_rank'][rank]
                        total['accepted_by_rank'][rank] += s['accepted_by_rank'][rank]
                    print(json.dumps({'prompt': index, 'drafts': s['draft_tokens'],
                                      'accepted': s['accepted_tokens'],
                                      'rate': s['acceptance_rate'],
                                      'per_rank': s['per_rank_acceptance']}), flush=True)
            finally:
                model.close(); drafter.close(); provider.close()
    except BaseException as exc:
        report['status'] = 'ERROR'; report['error'] = str(exc); raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
    rate = total['accepted_tokens'] / total['draft_tokens'] if total['draft_tokens'] else None
    report['total'] = total
    report['total']['acceptance_rate'] = rate
    report['total']['per_rank_acceptance'] = [a / d if d else None for a, d in
                                               zip(total['accepted_by_rank'], total['drafts_by_rank'])]
    report['total']['mean_acceptance_length'] = 1 + args.steps * (rate or 0.)
    report['status'] = 'DIAGNOSTIC'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'acceptance_rate': rate,
                      'per_rank_acceptance': report['total']['per_rank_acceptance'],
                      'mean_acceptance_length': report['total']['mean_acceptance_length'],
                      'drafts': total['draft_tokens']}, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
