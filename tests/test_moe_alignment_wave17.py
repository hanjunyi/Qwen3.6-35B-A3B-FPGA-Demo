# Created by hanjunyi
"""Host contracts for wave 17 MoE alignment work."""
import json
from pathlib import Path
import sys
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Wave17Tests(unittest.TestCase):
    def test_per_slot_cache_verify(self):
        cache = (ROOT / 'runtime/expert_cache.py').read_text()
        cli = (ROOT / 'tools/generate.py').read_text()
        for text in ('def verify(self,layer,slots,reader=None)', 'verify_mismatches',
                     'self.verify_calls<self.verify_limit', 'self.poisoned=True'):
            self.assertIn(text, cache)
        self.assertIn('--expert-cache-verify-limit', cli)
        self.assertIn("provider.cache.verify_limit=args.expert_cache_verify_limit", cli)
        self.assertIn("'expert_cache_verify_limit':args.expert_cache_verify_limit", cli)
        self.assertTrue((ROOT / 'tools/verify_expert_cache.py').exists())

    def test_npu_act_graph_and_switch(self):
        m = json.loads((ROOT / 'generated_moe_act/manifest_moe_act.json').read_text())
        self.assertEqual(m['schema'], 'q36-moe-act-v1')
        self.assertFalse(m['production_promoted'])
        header = (ROOT / 'generated_moe_act' / m['graph']['header']).read_text()
        self.assertIn('static void activate_step_1', header)
        self.assertEqual(header.count('static void elementwise_step_'), 2)
        bridge = (ROOT / 'runtime/moe_act_io.inc').read_text()
        module = (ROOT / 'runtime/moe_act.py').read_text()
        linear = (ROOT / 'runtime/linear.py').read_text()
        cli = (ROOT / 'tools/generate.py').read_text()
        hal = (ROOT / 'runtime/fpga_hal.cpp').read_text()
        self.assertIn('q36_moe_act_mul_bind(', bridge)
        self.assertIn('MOE_ACT_CHANNELS', bridge)
        self.assertIn('def apply(self, gate, up)', module)
        self.assertIn('self.act.apply(pairs[:,0],pairs[:,1])', linear)
        self.assertIn("'--moe-npu-act'", cli)
        self.assertIn("'moe_npu_act':args.moe_npu_act", cli)
        self.assertIn('generated_moe_act/bindings_moe_act.h', hal)

    def test_exact_merge_and_prefill_coverage(self):
        m = json.loads((ROOT / 'generated_moe_merge/manifest_moe_merge.json').read_text())
        self.assertEqual(m['operator_chain'], ['elementwise add', 'elementwise mul', 'elementwise add'])
        header = (ROOT / 'generated_moe_merge' / m['graph']['header']).read_text()
        self.assertNotIn('static void activate_step_', header)
        module = (ROOT / 'runtime/moe_merge.py').read_text()
        model = (ROOT / 'runtime/model.py').read_text()
        self.assertIn('1.0 / (1.0 + np.exp(-float(scalar)))', module)
        self.assertIn('self.merge.apply(residual[t],routed[t],shared[t],scalar[t])', model)

    def test_no_default_change_and_attribution(self):
        cli = (ROOT / 'tools/generate.py').read_text()
        self.assertIn("'--moe-npu-act',action=argparse.BooleanOptionalAction,default=False", cli)
        self.assertIn("'--moe-npu-merge',action=argparse.BooleanOptionalAction,default=False", cli)
        self.assertIn("'--expert-cache-verify-limit',type=int,default=0", cli)
        for name in ('tools/verify_expert_cache.py', 'tools/compare_moe_act.py',
                     'runtime/moe_act.py', 'runtime/moe_act_io.inc'):
            self.assertIn('Created by hanjunyi', (ROOT / name).read_text()[:160], name)


if __name__ == '__main__':
    unittest.main()
