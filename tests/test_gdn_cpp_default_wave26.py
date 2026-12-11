# Created by hanjunyi
"""Host contracts for wave 26: C++ FP32 GDN default and scratch reuse."""
import json
from pathlib import Path
import sys
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Wave26Tests(unittest.TestCase):
    def test_cli_default_is_cpp_with_numpy_fallback(self):
        cli = (ROOT / 'tools/generate.py').read_text()
        self.assertIn("default='cpp'", cli)
        self.assertIn("choices=['numpy','cpp'", cli)
        self.assertIn("'gdn_backend':args.gdn_backend", cli)

    def test_kernel_scratch_reused(self):
        cpp = (ROOT / 'runtime/cpu_kernels.cpp').read_text()
        self.assertIn('std::vector<float> mixed,q,k;', cpp)
        self.assertIn('mixed(8192),q(2048),k(2048)', cpp)
        self.assertIn('auto& mixed=g.mixed;auto& q=g.q;auto& k=g.k;', cpp)
        self.assertNotIn('std::vector<float> mixed(8192),q(2048),k(2048);', cpp)
        self.assertTrue((ROOT / 'build/cpu_kernels.so').exists())

    @unittest.skipUnless(all((ROOT / f'runs/wave26_pair_cpp_{i}/run.json').exists()
                             for i in (1, 2, 3)), 'wave26 board evidence not in this checkout')
    def test_board_pairs_are_exact(self):
        for i in (1, 2, 3):
            a = json.loads((ROOT / f'runs/wave26_pair_cpp_{i}/run.json').read_text())
            b = json.loads((ROOT / f'runs/wave26_pair_numpy_{i}/run.json').read_text())
            self.assertEqual(a['generated_ids'], b['generated_ids'])
            self.assertEqual(a['text'], b['text'])
            self.assertLess(a['model_stats']['cpu_math_s'], b['model_stats']['cpu_math_s'])
        self.assertTrue((ROOT / 'WAVE26_CPP_GDN.md').exists())


if __name__ == '__main__':
    unittest.main()
