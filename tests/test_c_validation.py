# Created by hanjunyi
"""C range guards and deterministic state-owner lifecycle, no hardware."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.c_validation import require_fp16_range, scaled_norm_rows, recurrent_inputs


class RangeTests(unittest.TestCase):
    def test_fp16_range_rejects_nonfinite_and_overflow(self):
        for values in [[float('nan')], [float('inf')], [65505.]]:
            with self.assertRaises(ValueError):
                require_fp16_range(values, 'test')
        require_fp16_range([-65504., 0, 65504.], 'test')

    def test_scaled_rows_preserve_epsilon_algebra(self):
        rng = np.random.default_rng(2)
        x = rng.normal(0, .001, (32, 128)).astype(np.float32)
        rows = scaled_norm_rows(x, .001)
        self.assertEqual(rows.shape, (32, 512))
        self.assertTrue(np.isfinite(rows).all())
        self.assertTrue((rows[:, 129:] == 0).all())
        scale = rows[:, 128:129] / .001
        np.testing.assert_allclose(rows[:, :128] / scale, x, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(np.log2(scale), np.rint(np.log2(scale)))

    def test_recurrent_gate_and_scaled_value_guards(self):
        q = np.zeros((32, 128), np.float32)
        k = np.zeros_like(q)
        v = np.zeros_like(q)
        a = np.ones(32, np.float32)
        b = np.ones_like(a) * .5
        recurrent_inputs(q, k, v, a, b)
        v[0, 0] = 64.
        with self.assertRaises(ValueError):
            recurrent_inputs(q, k, v, a, b)
        v.fill(0)
        a[0] = 1.1
        with self.assertRaises(ValueError):
            recurrent_inputs(q, k, v, a, b)


if __name__ == '__main__':
    unittest.main()
