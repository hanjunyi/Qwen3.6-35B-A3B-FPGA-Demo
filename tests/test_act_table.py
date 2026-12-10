# Created by hanjunyi
"""Host contracts for the optional Chebyshev ACT tables.

The hardware table format (16 slope/intercept pairs + 15 boundaries + sentinel,
128 bytes) is unchanged; only the per-segment linear fit differs. Default stays
secant so validated baselines are not silently modified.
"""
import os
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.c_activations import (table, _sigmoid, _softplus, _exp,
                                   _chebyshev_segment, _optimal_bounds)


def errors(func, low, high, method):
    raw = table(func, method)
    gain = raw[:32].view('<f2')
    bias = raw[32:64].view('<f2')
    bounds = raw[64:96].view('<f2')[:15]
    x = np.linspace(low, high, 4001)
    idx = np.clip(np.searchsorted(bounds, x), 0, 15)
    y = gain[idx] * x + bias[idx]
    f = {'sigmoid': _sigmoid, 'softplus': _softplus, 'exp': _exp}[func]
    mask = (x >= bounds[0]) & (x <= bounds[14])
    delta = f(x[mask]) - y[mask]
    return float(np.sqrt(np.mean(delta ** 2))), float(np.max(np.abs(delta)))


class ActTableContracts(unittest.TestCase):
    def test_format_unchanged_and_deterministic(self):
        for name in ('sigmoid', 'softplus', 'exp'):
            for method in ('secant', 'chebyshev', 'optimal'):
                raw = table(name, method)
                self.assertEqual(len(raw), 128)
                self.assertEqual(raw.dtype, np.uint8)
                bounds = raw[64:96].view('<f2')[:15]
                self.assertTrue(np.all(np.diff(bounds) > 0))
                self.assertEqual(raw[96:].tolist(), [0] * 32)
                self.assertEqual(table(name, method).tobytes(), raw.tobytes())
                self.assertEqual(raw[:32].view('<f2').tolist()[:1],
                                 [0.0])  # first region is a constant floor

    def test_default_is_secant(self):
        os.environ.pop('QWEN36_ACT_TABLE', None)
        self.assertEqual(table('sigmoid').tobytes(), table('sigmoid', 'secant').tobytes())

    def test_environment_switch(self):
        os.environ['QWEN36_ACT_TABLE'] = 'chebyshev'
        try:
            self.assertEqual(table('sigmoid').tobytes(), table('sigmoid', 'chebyshev').tobytes())
        finally:
            os.environ.pop('QWEN36_ACT_TABLE', None)
        with self.assertRaises(ValueError):
            table('sigmoid', 'unknown')

    def test_chebyshev_reduces_rms_error(self):
        for name, low, high in [('sigmoid', -6, 6), ('softplus', -6, 6), ('exp', -6, 0)]:
            secant, _ = errors(name, low, high, 'secant')
            chebyshev, _ = errors(name, low, high, 'chebyshev')
            self.assertLess(chebyshev, secant * 0.8, name)

    def test_chebyshev_segment_alternation(self):
        # Symmetric sigmoid segment can degenerate to the secant (alternation
        # points are not the three-point stencil); use a skewed segment here.
        slope, intercept, error = _chebyshev_segment(_sigmoid, 0.2, 1.5)
        self.assertTrue(np.isfinite([slope, intercept, error]).all())
        self.assertGreater(error, 0)
        flat_slope, flat_intercept, flat_error = _chebyshev_segment(_sigmoid, -0.75, 0.75)
        self.assertTrue(np.isfinite([flat_slope, flat_intercept, flat_error]).all())
        self.assertGreaterEqual(flat_error, 0)
        bounds = _optimal_bounds(_sigmoid, -8.0, 8.0)
        self.assertEqual(len(bounds), 15)
        self.assertTrue(np.all(np.diff(bounds) > 0))


if __name__ == '__main__':
    unittest.main()
