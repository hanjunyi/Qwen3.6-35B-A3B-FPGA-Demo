# Created by hanjunyi
"""Host contracts for wave 32: native resident-MoE plane construction."""
import json
import sys
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Wave32Tests(unittest.TestCase):
    def test_native_entry_and_no_buffer_overflow(self):
        io = (ROOT / 'runtime/moe_resident_io.inc').read_text()
        self.assertIn('static int q36_moe_resident_run(', io)
        self.assertIn('extern "C" int q36_moe_resident_fast_io(', io)
        self.assertIn('MOE_RES_PLANGROUP_BYTES=352', io)
        self.assertIn('io.reserve(bytes+4096)', io)
        self.assertIn('for(int port=0;port<32;++port) {', io)
        self.assertIn('io.transfer(true,uint64_t(port)*(1ull<<28)+MOE_RES_PLANES,bytes)', io)
        self.assertNotIn('port*bytes+off', io)  # the overflow version wrote 32 ports at once
        py = (ROOT / 'runtime/moe_resident.py').read_text()
        self.assertIn('q36_moe_resident_fast_io', py)
        self.assertIn('C.POINTER(C.c_uint64), PTR, PTR,', py)
        self.assertIn('if self.fast:', py)
        self.assertIn('# Exact host-plane reference used by the A/B switch.', py)

    def test_cli_default_off_and_report_field(self):
        cli = (ROOT / 'tools/generate.py').read_text()
        self.assertIn("'--moe-resident-fast',action=argparse.BooleanOptionalAction,default=False", cli)
        self.assertIn("'moe_resident_fast':args.moe_resident_fast", cli)
        self.assertIn('resident_fast=args.moe_resident_fast', cli)
        linear = (ROOT / 'runtime/linear.py').read_text()
        self.assertIn('fast=resident_fast', linear)
        self.assertTrue((ROOT / 'WAVE32_NATIVE_MOE_PLANES.md').exists())

    @unittest.skipUnless(all((ROOT / f'runs/fastfix_npu_r{i}_on/run.json').exists()
                             for i in (1, 2, 3)), 'wave32 board evidence not in this checkout')
    def test_paired_rounds_exact_and_host_work_reduced(self):
        off, on, self_off, self_on = [], [], [], []
        for i in (1, 2, 3):
            a = json.loads((ROOT / f'runs/fastfix_npu_r{i}_off/run.json').read_text())
            b = json.loads((ROOT / f'runs/fastfix_npu_r{i}_on/run.json').read_text())
            self.assertEqual(a['generated_ids'], b['generated_ids'])
            self.assertEqual(a['text'], b['text'])
            self.assertFalse(a['optimization']['moe_resident_fast'])
            self.assertTrue(b['optimization']['moe_resident_fast'])
            off.append(a['decode_tokens_per_s']); on.append(b['decode_tokens_per_s'])
            ta = json.loads((ROOT / f'evidence/pipeline_profile_fastfix_npu_r{i}_off.json').read_text())['call_tree']
            tb = json.loads((ROOT / f'evidence/pipeline_profile_fastfix_npu_r{i}_on.json').read_text())['call_tree']
            self_off.append(ta['experts.resident_chain@decode']['self_s'])
            self_on.append(tb['experts.resident_chain@decode']['self_s'])
        self.assertGreater(sum(on) / 3 / (sum(off) / 3), 1.01)
        self.assertGreater(sum(self_off) - sum(self_on), 2.5)
        for i in (1, 2, 3):
            a = json.loads((ROOT / f'runs/fastfix_cpp_r{i}_off/run.json').read_text())
            b = json.loads((ROOT / f'runs/fastfix_cpp_r{i}_on/run.json').read_text())
            self.assertEqual(a['generated_ids'], b['generated_ids'])


if __name__ == '__main__':
    unittest.main()
