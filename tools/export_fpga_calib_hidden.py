# Created by hanjunyi
"""Export board-side (NPU INT4 path) target hidden for MTP recalibration.

The quantization script's GPTQ calibration inputs Xs are hidden produced by
vLLM FP GEMM on dequantized INT4 weights; the board produces hidden through
hardware INT4 MVM/FP20->FP16 reduction. This tool exports the board's final-norm
target hidden aligned to prompt/position so the quant side can use board-side
hidden as calibration inputs (MTP adaptation to the NPU numeric path).

Diagnostic/enablement tool: shared lock finite wait, no kill, no default change,
no writes to other projects.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.linear import FPGALinear
from runtime.model import Decoder
from runtime.speculative import EOS
from runtime.fpga_lock import FPGAInUseError
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--prompt', default='你好，请用一句话介绍自己。')
    p.add_argument('--tokens', type=int, default=8, help='Generated tokens whose hidden is also exported')
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists() or Path(str(output) + '.npy').exists() or Path(str(output) + '.json').exists():
        raise FileExistsError(output)
    if not 0 <= args.tokens <= 64:
        raise ValueError('--tokens must be 0..64')
    report = {'created_by': 'hanjunyi', 'schema': 'q36-board-calib-hidden-v1',
              'status': 'RUNNING', 'scope': 'board-side NPU INT4 final-norm hidden',
              'note': 'vLLM GPTQ calibration Xs should use these hidden instead of FP-GEMM hidden'}
    try:
        with FPGA(wait_seconds=args.wait_seconds) as board:
            assets = Assets()
            provider = FPGALinear(assets, board, slots=86)
            model = Decoder(assets, provider, gdn_backend='numpy', moe_backend='batch',
                            moe_prefill_groups=True)
            tokenizer = AutoTokenizer.from_pretrained(str(assets.tokenizer), local_files_only=True)
            try:
                ids = tokenizer.apply_chat_template(
                    [{'role': 'user', 'content': args.prompt}], tokenize=True,
                    add_generation_prompt=True, enable_thinking=False, return_dict=False)
                if hasattr(ids, 'keys'): ids = ids['input_ids']
                ids = [int(t) for t in ids]
                rows = model.prefill(ids, return_all=True)
                hidden = [model.normalized_hidden(row).astype(np.float16) for row in rows]
                tokens = list(ids)
                token = int(model.lm_token(rows[-1], False)[0])
                for step in range(args.tokens):
                    tokens.append(token)
                    row = model.step_hidden(token)
                    hidden.append(model.normalized_hidden(row).astype(np.float16))
                    token = int(model.lm_token(row, False)[0])
                    if token in EOS: break
                data = np.stack(hidden)
                report.update(status='COMPLETED', prompt_ids=ids, tokens=tokens,
                              positions=list(range(len(hidden))), shape=list(data.shape),
                              dtype='float16', bytes=int(data.nbytes),
                              alignment='hidden[i] = final norm of main-model output at position i')
                np.save(str(output) + '.npy', data)
            finally:
                model.close(); provider.close()
    except BaseException as exc:
        report['status'] = 'ERROR'; report['error'] = str(exc); raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        Path(str(output) + '.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('prompt_ids', 'tokens', 'positions')},
                     indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
