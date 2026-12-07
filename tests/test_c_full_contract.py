# Created by hanjunyi
"""Full-C graph/layout/activation-table contracts without FPGA access."""
import json
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.c_activations import table, norm_ports  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def apply_table(name, x):
    raw = table(name)[:96].view('<f2').astype(np.float64)
    gain, bias, region = raw[:16].copy(), raw[16:32].copy(), raw[32:]
    x = np.asarray(x, dtype=np.float64)
    indices = np.searchsorted(region[:15], x, side='right')
    return gain[indices] * x + bias[indices]


class FullCContracts(unittest.TestCase):
    def test_recurrence_has_real_state_and_distinct_inputs(self):
        manifest = json.loads((ROOT / 'generated_c/manifest_c.json').read_text())
        graphs = {g['name']: g for g in manifest['graphs']}
        self.assertEqual(len(graphs), 6)
        for g in graphs.values():
            symbols = [i['symbol'] for i in g['inputs']]
            self.assertEqual(len(symbols), len(set(symbols)))
            self.assertTrue(set(symbols).isdisjoint(o['symbol'] for o in g['outputs']))
            source = (ROOT / 'generated_c' / (g['name'] + '.h')).read_text()
            self.assertIn('model_run(', source)
            self.assertIn('CSB_Write(', source)
        source = (ROOT / 'generated_c/q36_c_recurrence.h').read_text()
        self.assertIn('kvcache2hbm_step', source)
        self.assertIn('mvm_f16xf16_step', source)

    def test_state_and_scratch_regions(self):
        self.assertLessEqual(0x0f000000 + 40 * 0x42000, 1 << 28)
        self.assertGreater(0x0f000000, 0x0d000000)
        self.assertLess(0x0e800000 + 32 * 8320, 0x0ee00000)
        self.assertLess(0x0ee00000 + 0x10000, 0x0ef00000)

    def test_epsilon_channel_algebra(self):
        rng = np.random.default_rng(1)
        x = rng.normal(0, .01, (32, 128))
        eps = 1e-6
        augmented = np.c_[x, np.full((32, 1), np.sqrt(eps))]
        np.testing.assert_allclose(np.sum(augmented ** 2, axis=1), np.sum(x * x, axis=1) + eps)
        augmented = np.c_[x, np.full((32, 1), np.sqrt(128 * eps))]
        np.testing.assert_allclose(np.sum(augmented ** 2, axis=1) / 128, np.mean(x * x, axis=1) + eps)

    def test_minimax_activation_tables(self):
        np.testing.assert_array_equal(table('silu'), table('sigmoid'))
        cases = [
            ('sigmoid', np.linspace(-8, 8, 4097), lambda x: 1 / (1 + np.exp(-x)), .005),
            ('softplus', np.linspace(-8, 8, 4097), lambda x: np.logaddexp(0, x), .01),
            ('exp', np.linspace(-20, 0, 4097), np.exp, .01),
        ]
        for name, x, expected_fn, tolerance in cases:
            t = table(name)
            self.assertEqual(t.nbytes, 128)
            self.assertTrue(np.isfinite(t[:96].view('<f2')).all())
            self.assertTrue((t[96:] == 0).all())
            actual = apply_table(name, x)
            expected = expected_fn(x)
            self.assertLess(float(np.max(np.abs(actual - expected))), tolerance, name)

    def test_norm_ports_contiguous_lane_packing(self):
        weight = np.arange(128, dtype=np.float16)
        words = norm_ports(weight).view('<u4')
        restored = (words.reshape(32, 2, 8).transpose(1, 0, 2).reshape(-1) >> 16).astype('<u2').view('<f2')
        np.testing.assert_array_equal(restored[:128], weight)
        self.assertTrue((restored[128:] == 0).all())


if __name__ == '__main__':
    unittest.main()
