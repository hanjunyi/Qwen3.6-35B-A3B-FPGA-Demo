# Created by hanjunyi
"""Quantify the board NPU vs FP-GEMM hidden distribution shift.

Same prompt, same INT4 assets: prefill hidden on the NPU INT4 path and on the
CPU FP32 dequantized GEMM path, then measure relative L2/cosine and the residual
after a global scale or a per-channel affine fit (in-sample and cross-fit). This
decides whether an in-Demo compensation layer could recover the FP-GEMM hidden
distribution that MTP was calibrated against. Shared lock finite wait, no kill.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.fpga import FPGA
from runtime.linear import FPGALinear, CPULinear
from runtime.model import Decoder
from runtime.fpga_lock import FPGAInUseError
from transformers import AutoTokenizer


def metrics(a, b):
    return {'relative_l2': float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)),
            'cosine': float(np.sum(a * b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--prompt', default='你好，请用一句话介绍自己。')
    p.add_argument('--wait-seconds', type=float, default=20)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    assets = Assets()
    tokenizer = AutoTokenizer.from_pretrained(str(assets.tokenizer), local_files_only=True)
    ids = tokenizer.apply_chat_template([{'role': 'user', 'content': args.prompt}],
                                        tokenize=True, add_generation_prompt=True,
                                        enable_thinking=False, return_dict=False)
    if hasattr(ids, 'keys'): ids = ids['input_ids']
    ids = [int(t) for t in ids]
    report = {'created_by': 'hanjunyi', 'status': 'RUNNING', 'prompt_len': len(ids),
              'scope': 'board NPU INT4 hidden vs CPU FP32 dequant GEMM hidden'}
    with FPGA(wait_seconds=args.wait_seconds) as board:
        provider = FPGALinear(assets, board, slots=86)
        npu = Decoder(assets, provider, gdn_backend='numpy', moe_backend='batch',
                      moe_prefill_groups=True)
        try:
            rows = npu.prefill(ids, return_all=True)
            h_npu = np.stack([npu.normalized_hidden(r) for r in rows])
        finally:
            npu.close(); provider.close()
    cpu = Decoder(assets, CPULinear(assets), gdn_backend='numpy', moe_backend='serial')
    rows = cpu.prefill(ids, return_all=True)
    h_cpu = np.stack([cpu.normalized_hidden(r) for r in rows])
    report['raw'] = metrics(h_npu, h_cpu)
    s = float(np.sum(h_npu * h_cpu) / max(np.sum(h_npu * h_npu), 1e-30))
    report['global_scale'] = {'scale': s, **metrics(h_npu * s, h_cpu)}
    # Per-channel affine, fit on even positions, test on odd (cross-fit).
    train, test = h_npu[::2], h_cpu[::2]
    te_x, te_y = h_npu[1::2], h_cpu[1::2]
    a = np.zeros(h_npu.shape[1], np.float64)
    b = np.zeros(h_npu.shape[1], np.float64)
    for c in range(h_npu.shape[1]):
        x, y = train[:, c], test[:, c] if False else h_cpu[::2][:, c]
        vx = float(np.var(x))
        a[c] = float(np.cov(x, y, bias=True)[0, 1] / vx) if vx > 1e-30 else 1.
        b[c] = float(np.mean(y) - a[c] * np.mean(x))
    fit = train * a[None, :] + b[None, :]
    cross = te_x * a[None, :] + b[None, :]
    report['per_channel_affine'] = {'in_sample': metrics(fit, h_cpu[::2]),
                                   'cross_fit': metrics(cross, te_y),
                                   'scale_mean': float(np.mean(a)), 'scale_std': float(np.std(a)),
                                   'bias_abs_mean': float(np.mean(np.abs(b)))}
    report['status'] = 'DIAGNOSTIC'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except FPGAInUseError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
