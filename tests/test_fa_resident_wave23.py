# Created by hanjunyi
"""Host contracts for the #5 FA resident chain (diagnostic, default off)."""
import json
from pathlib import Path
import sys
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Wave23Tests(unittest.TestCase):
    def test_generated_gate_header(self):
        m = json.loads((ROOT / 'generated_fa_gate/manifest_fa_gate.json').read_text())
        self.assertEqual(m['schema'], 'q36-fa-gate-v1')
        self.assertEqual(m['steps'], 3)
        self.assertFalse(m['production_promoted'])
        h = (ROOT / 'generated_fa_gate/q36_fa_gate.h').read_text()
        self.assertEqual(h.count('static void activate_step_'), 1)
        self.assertEqual(h.count('static void elementwise_step_'), 2)
        bindings = (ROOT / 'generated_fa_gate/bindings_fa_gate.h').read_text()
        self.assertIn('q36_fa_gate::runtime0=outputs[0];', bindings)
        self.assertIn('q36_fa_gate::runtime1=params[2];', bindings)

    def test_bridge_is_single_entry_continuous(self):
        src = (ROOT / 'runtime/fa_resident_io.inc').read_text()
        self.assertIn('q36_fa_resident_io(', src)
        self.assertIn('q36_fa_full_bind(h,token,last_token,hbm,runtime,hbm_cache);', src)
        self.assertIn('q36_fa_gate_bind(h,gate_in,gate_p,gate_out);', src)
        self.assertIn('q36_run_backend_graph(h,11,oproj_p,FA_RES_CTX,oproj_out)', src)
        self.assertEqual(src.count('q36_receive_feature(io,attention,2048,FA_RES_ATTN);'), 1)
        self.assertIn('runtime[4]=runtime[3]+128;', src)
        self.assertIn('q36_fa_resident_core_io(', src)
        self.assertIn('q36_fa_resident_act_probe(', src)

    def test_default_off_and_failure_recorded(self):
        cli = (ROOT / 'tools/generate.py').read_text()
        self.assertIn("'--fa-resident',action=argparse.BooleanOptionalAction,default=False", cli)
        self.assertIn('fa_resident=args.fa_resident', cli)
        model = (ROOT / 'runtime/model.py').read_text()
        self.assertIn('fa_resident=False):', model)
        doc = (ROOT / 'WAVE23_FA_RESIDENT.md').read_text()
        self.assertIn('验收不通过', doc)
        self.assertIn('0.121', doc)
        audit = (ROOT / 'HOST_HBM_BOUNDARY_AUDIT.md').read_text()
        self.assertIn('已实现、验收不通过', audit)
        for name in ('tools/compare_fa_resident.py', 'runtime/fa_resident.py'):
            self.assertIn('Created by hanjunyi', (ROOT / name).read_text()[:160], name)
