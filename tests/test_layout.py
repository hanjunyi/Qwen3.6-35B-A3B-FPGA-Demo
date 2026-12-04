# Created by hanjunyi
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.layout import pack_feature, unpack_feature, pack_weight, unpack_weight, identity_bn


class LayoutTests(unittest.TestCase):
    def test_features(self):
        for tokens, channels in [(1, 32), (3, 128), (4, 2048), (1, 8192), (2, 513)]:
            x = np.arange(tokens * channels).reshape(tokens, channels).astype(np.float16)
            p = pack_feature(x)
            np.testing.assert_array_equal(unpack_feature(p, channels, tokens), x)
            self.assertEqual(p[0, 0, 0, 0], x[0, 0])
            if channels >= 32:
                self.assertEqual(p[1, 0, 0, 0], x[0, 16])
    def test_weights(self):
        rng = np.random.default_rng(22)
        for o, i in [(32, 128), (33, 512), (512, 2048), (256, 4096)]:
            q = rng.integers(-7, 8, (o, i), dtype=np.int32)
            s = rng.uniform(.01, .1, (o, (i + 127) // 128)).astype(np.float16)
            p = pack_weight(q, s)
            qi, si = unpack_weight(p, o, i)
            np.testing.assert_array_equal(qi, q)
            np.testing.assert_array_equal(si, s)
            # First scale pair and first weight pair in each output row's port.
            np.testing.assert_array_equal(p[0, :32].view('<f2')[:min(16, s.shape[1])], s[0, :16])
            self.assertEqual(int(p[0, 32]), (int(q[0, 0]) & 15) | ((int(q[0, 1]) & 15) << 4))
    def test_zero_scale(self):
        q = np.zeros((32, 128), dtype=np.int32)
        s = np.zeros((32, 1), dtype=np.float16)
        pack_weight(q, s)
        q[0, 0] = 1
        restored_q, restored_s = unpack_weight(pack_weight(q, s), 32, 128)
        np.testing.assert_array_equal(restored_q, q)
        self.assertEqual(restored_s[0, 0], 0)
        s[0, 0] = np.nan
        with self.assertRaises(ValueError):
            pack_weight(q, s)
    def test_bn(self):
        bn = identity_bn(2048)
        self.assertEqual(bn.shape, (32, 64))
        self.assertTrue((bn == 0x3c000000).all())

if __name__ == '__main__':
    unittest.main()
