# Created by hanjunyi
"""Host contracts for the 30b-style fused expert chain (wave 22)."""
import json
from pathlib import Path
import sys
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Wave22Tests(unittest.TestCase):
    def test_generated_header_owns_all_csr_steps(self):
        m = json.loads((ROOT / 'generated_moe_resident/manifest_moe_resident.json').read_text())
        self.assertEqual(m['schema'], 'q36-moe-resident-v1')
        self.assertEqual(m['steps'], 7)
        self.assertFalse(m['production_promoted'])
        h = (ROOT / 'generated_moe_resident/q36_moe_resident.h').read_text()
        self.assertEqual(h.count('static void mvm_f16xi4_step_'), 3)
        self.assertEqual(h.count('static void elementwise_step_'), 3)
        self.assertEqual(h.count('static void activate_step_'), 1)
        self.assertIn('static void model_run(HANDLE& device)', h)
        bindings = (ROOT / 'generated_moe_resident/bindings_moe_resident.h').read_text()
        self.assertIn('q36_moe_resident::model_run(device);', bindings)
        self.assertIn('q36_moe_resident::hbm8=params[7];', bindings)

    def test_bridge_uploads_once_and_reads_back_once(self):
        src = (ROOT / 'runtime/moe_resident_io.inc').read_text()
        self.assertIn('q36_moe_resident_io(', src)
        self.assertEqual(src.count('q36_moe_upload_rows('), 1)
        self.assertEqual(src.count('q36_moe_receive_rows('), 1)
        self.assertNotIn('q36_receive_feature(', src)
        self.assertIn('q36_moe_resident_bind(h,in,p,out);', src)
        self.assertIn('MOE_RES_SCRATCH', src)

    def test_python_driver_scaling_and_scope(self):
        src = (ROOT / 'runtime/moe_resident.py').read_text()
        for text in ("table('silu', 'optimal')", 'identity_bn(512, inv_in)',
                     'identity_bn(2048, inv_scale)', 'SCALE_EXP = 8',
                     'count > 128 or (not common_input and not self.prefill_enabled)'):
            self.assertIn(text, src)
        linear = (ROOT / 'runtime/linear.py').read_text()
        self.assertIn("if hasattr(self,'moe_chain'):", linear)
        self.assertIn('self.moe_chain=MoeResident(self,prefill_enabled=resident_prefill,reuse=resident_reuse,fast=resident_fast)', linear)
        self.assertNotIn('self.resident=MoeResident', linear)

    def test_cli_default_and_fallback(self):
        cli = (ROOT / 'tools/generate.py').read_text()
        self.assertIn("'--moe-resident-chain',action=argparse.BooleanOptionalAction,default=True", cli)
        self.assertIn('resident_chain=args.moe_resident_chain', cli)
        self.assertIn("'moe_resident_chain':args.moe_resident_chain", cli)
        tool = (ROOT / 'tools/compare_moe_resident.py').read_text()
        self.assertIn("('batch', ['--no-moe-resident-chain'])", tool)
        self.assertIn('Created by hanjunyi', tool[:160])

    def test_board_evidence(self):
        r = json.loads(Path('/tmp/moe_resident_ab_v1/SUMMARY.json').read_text())
        self.assertEqual(r['status'], 'PASS')
        self.assertTrue(r['ids_equal'] and r['text_equal'])
        self.assertTrue(all(c['relative_l2'] < .02 for c in r['micro']))
        self.assertLess(r['dialog']['resident']['dma_calls'], r['dialog']['batch']['dma_calls'])

    def test_prefill_extension_is_opt_in_and_audited(self):
        cli = (ROOT / 'tools/generate.py').read_text()
        self.assertIn("'--moe-resident-prefill',action=argparse.BooleanOptionalAction,default=False", cli)
        self.assertIn('resident_prefill=args.moe_resident_prefill', cli)
        driver = (ROOT / 'runtime/moe_resident.py').read_text()
        self.assertIn('prefill_enabled=False', driver)
        self.assertIn('not common_input and not self.prefill_enabled', driver)
        bridge = (ROOT / 'runtime/moe_resident_io.inc').read_text()
        self.assertIn('count>128', bridge)
        self.assertTrue((ROOT / 'HOST_HBM_BOUNDARY_AUDIT.md').exists())

if __name__ == '__main__':
    unittest.main()
