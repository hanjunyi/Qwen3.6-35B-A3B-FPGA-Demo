# Created by hanjunyi
"""Host contracts for QWEN3_LN_CPU_LAYERS and generated NPU LN graphs."""
import os
import subprocess
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class LNSwitchContracts(unittest.TestCase):
    def test_parse_default_and_values(self):
        from runtime.ln import parse_ln_cpu_layers, cpu_ln_selected, pack_ln_weight, verify_ln_manifest
        os.environ.pop('QWEN3_LN_CPU_LAYERS', None)
        self.assertEqual(parse_ln_cpu_layers(), -1)
        self.assertEqual(parse_ln_cpu_layers('0'), 0)
        self.assertFalse(cpu_ln_selected(0, -1))
        self.assertTrue(cpu_ln_selected(0, 0))
        self.assertFalse(cpu_ln_selected(1, 0))
        m = verify_ln_manifest()
        self.assertEqual(m['schema'], 'q36-ln-v1')
        self.assertEqual(len(m['graphs']), 3)
        for graph in m['graphs']:
            self.assertIn('norm_step_1', (ROOT / 'generated_ln' / graph['header']).read_text())
        for heads, chin, ports_bytes in ((1, 2048, 256), (16, 256, 1024), (2, 256, 128)):
            gain = np.ones(heads * chin, dtype=np.float32)
            plane = pack_ln_weight(gain, heads, chin)
            self.assertEqual(plane.shape, (32, ports_bytes))
            self.assertEqual(plane.dtype, np.uint8)
            self.assertTrue(np.any(plane))
        with self.assertRaises(ValueError):
            parse_ln_cpu_layers('bad')

    def test_batch_cpu_ln_keeps_shape(self):
        """Prefill passes (tokens,2048) to _ln; CPU-selected layers must stay 2-D."""
        from runtime.assets import Assets
        from runtime.linear import CPULinear
        from runtime.model import Decoder
        import numpy as np
        assets = Assets()
        model = Decoder(assets, CPULinear(assets), [0], gdn_backend='numpy',
                        attention_backend='cpu', ln_cpu_layers=39)
        try:
            batch = np.ones((3, 2048), dtype=np.float32)
            out = model._ln(batch, 'block00.input_layernorm', 0)
            self.assertEqual(out.shape, (3, 2048))
        finally:
            model.close()

    def test_runtime_never_calls_unsupported_head_ln(self):
        fa = (ROOT / 'runtime/fa.py').read_text()
        model = (ROOT / 'runtime/model.py').read_text()
        self.assertNotIn('ln_device.apply(1', fa)
        self.assertNotIn('ln_device.apply(2', fa)
        self.assertNotIn('ln_device=self.ln_device', model)
        self.assertIn('MAX_CH_per_HEAD=128', fa)

    def test_ln_weight_uses_one_plus_gain(self):
        """CPU rms_norm is zero-centered (1+w); NPU LN plane must match."""
        import numpy as np
        from runtime.ln import pack_ln_weight
        gain = np.zeros(2048, dtype=np.float32)
        plane = pack_ln_weight(gain, 1, 2048)
        words = plane.view(np.uint32)
        # int32 word = FP16 gain<<16 | FP16 bias(0); gain must be 1.0 (0x3c00)
        self.assertEqual(int(words[0, 0]) >> 16, 0x3c00)
        self.assertEqual(int(words[0, 0]) & 0xffff, 0)
