# Created by hanjunyi
"""Host contracts for wave 21 MTP acceptance diagnostics and fixes."""
from pathlib import Path
import sys
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.speculative import SpeculativeDecoder
from runtime.state_checkpoint import snapshot_mixer, restore_mixer


class Wave21Tests(unittest.TestCase):
    def test_per_rank_report_fields(self):
        src = (ROOT / 'runtime/speculative.py').read_text()
        for text in ("'drafts_by_rank':[0]*8", "'accepted_by_rank':[0]*8",
                     "result['per_rank_acceptance']", "result['mean_acceptance_length']"):
            self.assertIn(text, src)
        # Report math on a synthetic stats object.
        engine = object.__new__(SpeculativeDecoder)
        engine.steps = 2
        engine.verify = 'serial'
        engine.adaptive = False
        engine.window = 2
        engine.stats = {'draft_tokens': 10, 'accepted_tokens': 5, 'rounds': 5,
                        'drafts_by_rank': [5, 5, 0, 0, 0, 0, 0, 0],
                        'accepted_by_rank': [4, 1, 0, 0, 0, 0, 0, 0]}
        r = engine.report()
        self.assertEqual(r['acceptance_rate'], 0.5)
        self.assertEqual(r['per_rank_acceptance'][:2], [0.8, 0.2])
        self.assertEqual(r['mean_acceptance_length'], 2.0)

    def test_checkpoint_supports_device_full_attention(self):
        src = (ROOT / 'runtime/state_checkpoint.py').read_text()
        self.assertIn('def fa_device_snapshot', src)
        self.assertIn("type(mixer).__name__=='DeviceFullAttention'", src)
        self.assertIn("elif kind=='fa_device'", src)
        self.assertIn('0x0fc00000+(mixer.layer//4)*0x20000', src)

    def test_acceptance_number_is_measured_not_estimated(self):
        import json
        r = json.loads((ROOT / 'evidence/mtp_numeric_paths_v1.json').read_text())
        t = r['total']
        self.assertEqual((t['draft_tokens'], t['accepted_tokens']), (17, 11))
        self.assertAlmostEqual(t['acceptance_rate'], 11 / 17)
        self.assertEqual(t['drafts_by_rank'][:2], [9, 8])
        self.assertEqual(t['accepted_by_rank'][:2], [7, 4])
        self.assertTrue((ROOT / 'MTP_MVM_PRECISION_ANALYSIS.md').exists())
        deep = (ROOT / 'MTP_ACCEPTANCE_DEEP_DIVE.md').read_text()
        self.assertGreater(deep.count('**代码 '), 20)
        self.assertIn('## 11. 追加专题', deep)
        self.assertIn('finite_mismatched', (ROOT / 'evidence/fp16_roundtrip_v1.json').read_text())
        for section in ('## 0. 先读懂名词', '## 4. 两边 MVM 逐项差异', '## 7. 解决方案与可行性分析'):
            self.assertIn(section, deep)

    def test_mtp_cpu_chain_switch(self):
        cli = (ROOT / 'tools/generate.py').read_text()
        module = (ROOT / 'runtime/mtp_cpu.py').read_text()
        self.assertIn("'--mtp-cpu-chain',action=argparse.BooleanOptionalAction,default=False", cli)
        self.assertIn("--mtp-cpu-chain requires --backend cpu", cli)
        self.assertIn('CPUMTPHead(mtp_assets,model)', cli)
        self.assertIn("'cpu_chain':args.mtp_cpu_chain", cli)
        self.assertIn('if board:', cli)
        self.assertIn("if not args.mtp_cpu_chain:bind_cpu()", cli)
        self.assertIn("'MTP ACCEPTANCE: ", cli)
        self.assertIn('acceptance+f\'SETUP:', cli)
        self.assertIn('class CPUMTPHead', module)
        self.assertIn('self.target.lm_head', module)
        self.assertTrue((ROOT / 'tools/compare_mtp_numeric_paths.py').read_text().count('runtime.mtp_cpu') == 1)

    def test_cli_defaults_and_tools(self):
        cli = (ROOT / 'tools/generate.py').read_text()
        self.assertIn("'--mtp-adaptive-steps',action=argparse.BooleanOptionalAction,default=False", cli)
        self.assertIn('args.mtp_adaptive_steps)', cli)
        for name in ('tools/measure_mtp_acceptance.py', 'tools/compare_mtp_numeric_paths.py',
                     'tools/compare_mtp_cpu_mvm_large.py', 'tools/compare_mvm_precision.py',
                     'tools/export_fpga_calib_hidden.py', 'tools/compare_hidden_distribution.py',
                     'tools/test_fp16_roundtrip.py'):
            self.assertIn('Created by hanjunyi', (ROOT / name).read_text()[:160], name)


if __name__ == '__main__':
    unittest.main()
