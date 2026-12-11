# Created by hanjunyi
"""Host contracts for wave 27: same-precision C++ GDN compile flags."""
import json
from pathlib import Path
import sys
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Wave27Tests(unittest.TestCase):
    def test_native_isa_flags_preserve_contract_off(self):
        build = (ROOT / 'tools/build.py').read_text()
        self.assertIn("'-O3', '-march=native', '-ffp-contract=off'", build)
        self.assertIn("'-std=c++17', '-shared', '-fPIC'", build)

    def test_openmp_experiment_fully_reverted(self):
        cpp = (ROOT / 'runtime/cpu_kernels.cpp').read_text()
        cli = (ROOT / 'tools/generate.py').read_text()
        build = (ROOT / 'tools/build.py').read_text()
        policy = (ROOT / 'runtime/host_policy.py').read_text()
        self.assertNotIn('omp parallel for', cpp)
        self.assertNotIn('QWEN36_GDN_THREADS', cpp)
        self.assertNotIn('-fopenmp', build)
        self.assertNotIn('gdn-cpp-threads', cli)
        self.assertNotIn('cpus=1', policy)
        self.assertIn("default='cpp'", cli)

    @unittest.skipUnless(all((ROOT / f'runs/march_r{i}_base/run.json').exists()
                             for i in (1, 2, 3)), 'wave27 board evidence not in this checkout')
    def test_three_paired_rounds_are_exact(self):
        base = []
        native = []
        for i in (1, 2, 3):
            a = json.loads((ROOT / f'runs/march_r{i}_base/run.json').read_text())
            b = json.loads((ROOT / f'runs/march_r{i}_native/run.json').read_text())
            self.assertEqual(a['generated_ids'], b['generated_ids'])
            self.assertEqual(a['text'], b['text'])
            base.append(a['model_stats']['cpu_math_s'])
            native.append(b['model_stats']['cpu_math_s'])
        self.assertLess(sum(native) / 3, sum(base) / 3)
        self.assertTrue((ROOT / 'WAVE27_MICRO_OPT.md').exists())


if __name__ == '__main__':
    unittest.main()
