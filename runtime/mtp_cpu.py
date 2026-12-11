# Created by hanjunyi
"""CPU FP32 dequantized numeric path for the MTP block (diagnostic only).

Mirrors the quantization server's quant-mtp execution: INT4 quantized weights
are dequantized into FP32 GEMM instead of hardware INT4 MVM. The token decision
still uses the target model's LM head so greedy verification semantics are
unchanged. Used by --mtp-cpu-chain and tools/compare_mtp_numeric_paths.py.
"""
import numpy as np
from runtime.linear import CPULinear


class CPUMTPHead(CPULinear):
    """FP32 dequantized MTP block whose argmax delegates to the target LM head."""
    def __init__(self, assets, target):
        super().__init__(assets)
        self.target = target

    def argmax(self, x, read_logits=False):
        logits = self.target.lm_head(np.asarray(x, dtype=np.float32).reshape(2048))
        return int(np.argmax(logits)), logits if read_logits else None
