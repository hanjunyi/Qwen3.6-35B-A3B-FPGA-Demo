# Created by hanjunyi
"""Host-only contracts for the experimental NPU full-attention backend."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FADeviceContracts(unittest.TestCase):
    def test_manifest_and_headers(self):
        from runtime.fa import verify_fa_manifest
        m = verify_fa_manifest()
        self.assertEqual(m['schema'], 'q36-fa-v2')
        self.assertEqual(m['symbolic_params'], ['token', 'last_token'])
        self.assertEqual(m['heads']['head_dim'], 256)
        self.assertEqual(m['heads']['rotary_dim'], 64)
        self.assertFalse(m['production_promoted'])
        header = (ROOT / 'generated_fa/q36_fa_full.h').read_text()
        self.assertIn('static void model_run(HANDLE& device, int token, int last_token)', header)
        self.assertEqual(m['heads']['query_heads'], 16)
        self.assertEqual(m['heads']['kv_heads'], 2)
        self.assertTrue(m['host_rope'])
        self.assertIn('host_output_gate', m)
        for step in ('kvcache2hbm_step_1', 'mvm_f16xf16_step_2',
                     'elementwise_step_5', 'softmax_step_6',
                     'mvm_f16xf16_step_8', 'mvm_f16xf16_step_10'):
            self.assertIn(step, header)

    def test_default_backend_is_cpu_and_cli_guard(self):
        cli = (ROOT / 'tools/generate.py').read_text()
        self.assertIn("choices=['cpu','device'],default='device'", cli)
        self.assertIn("'NPU attention requires FPGA native I/O'", cli)
        self.assertIn("QWEN3_LN_CPU_LAYERS", cli)
        self.assertIn('EXPERIMENTAL NPU ATTENTION', cli)
        result = subprocess.run([sys.executable, '-I', str(ROOT / 'tools/generate.py'),
                                 '--attention-backend', 'device', '--backend', 'cpu',
                                 '--output', '/tmp/fa-invalid'], cwd=str(ROOT),
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('NPU attention requires FPGA native I/O', result.stderr)

    def test_bridge_and_diagnostic_contracts(self):
        bridge = (ROOT / 'runtime/fa_io.inc').read_text()
        python = (ROOT / 'runtime/fa.py').read_text()
        hal = (ROOT / 'runtime/fpga_hal.cpp').read_text()
        self.assertIn('Created by hanjunyi', bridge[:120])
        self.assertIn('q36_fa_full_bind', bridge)
        self.assertIn('q36_fa_probe', bridge)
        self.assertIn('FA_KV_BASE', bridge)
        self.assertIn('generated_fa/bindings_fa.h', hal)
        self.assertIn('fa_io.inc', hal)
        self.assertIn('def sigmoid', python)
        self.assertIn('partial_rope', python)
        self.assertIn('def verify_fa_manifest', python)
        self.assertIn("class DeviceFullAttention", python)
        self.assertIn('Optional npu_offload routes', python)
        self.assertIn('np.concatenate((gated0, gated1), axis=1).ravel()', python)


    def test_no_failed_slot_switch_in_production(self):
        bridge = (ROOT / 'runtime/fa_io.inc').read_text()
        for text in ('q36_fa_set_slot_comp', 'q36_fa_set_cache_high', 'q36_fa_set_cache_stride'):
            self.assertNotIn(text, bridge)
        self.assertIn('q36_fa_probe', bridge)
        self.assertTrue((ROOT / 'tools/diagnose_fa_kv.py').exists())

if __name__ == '__main__':
    unittest.main()
