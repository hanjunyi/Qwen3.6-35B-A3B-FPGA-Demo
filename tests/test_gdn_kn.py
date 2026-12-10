# Created by hanjunyi
"""Host-only K-narrow contracts: manifest, safety guard and no imported AUX/ELF."""
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
COMPILER = ROOT.parent / 'Qwen3.6-35B-A3B-Compiler'


class KNContracts(unittest.TestCase):
    def test_manifest_and_headers(self):
        from runtime.gdn_kn import verify_kn_manifest
        manifest = verify_kn_manifest()
        self.assertEqual(manifest['schema'], 'q36-gdn-kn-v1')
        self.assertEqual(len(manifest['graphs']), 6)
        self.assertEqual(manifest['transport']['warm_k_carrying_ports'], 1)
        self.assertFalse(manifest['transport']['bit_exact_engineering5_port'])

    def test_no_handwritten_csr_or_imported_artifacts(self):
        hal = (ROOT / 'runtime/fpga_hal.cpp').read_text()
        self.assertIn('q36_posted_write_flush(h, ', hal)
        self.assertNotIn('q36_start_guard_us', hal)
        self.assertNotIn('q36_wait_done_clear', hal)
        for name in ['runtime/gdn_kn_io.inc', 'runtime/gdn_kn.py',
                     'script/only_hbm/qwen36_gdn_kn_stage.py']:
            path = (COMPILER / name) if name.startswith('script/') else (ROOT / name)
            text = path.read_text()
            self.assertIn('Created by hanjunyi', text[:120])
            self.assertNotIn('CSB_Write(', text)
            self.assertNotIn('regs[', text)
            for forbidden in ['vhk158_text24', 'FROZEN_AUX', '.elf', 'R139', 'qdma_transport',
                              '192.168.50.50']:
                self.assertNotIn(forbidden, text)

    def test_cli_rejects_unsupported_modes_before_device_open(self):
        for extra in [['--no-mtp', '--backend', 'cpu'],
                      ['--no-mtp', '--backend', 'fpga', '--python-io'],
                      []]:
            command = [sys.executable, '-I', str(ROOT / 'tools/generate.py'),
                       '--gdn-backend', 'c-k-narrow', '--output', '/unused/kn-invalid', *extra]
            result = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(any(word in result.stderr for word in
                                ['requires --no-mtp', 'FPGA native I/O', 'Device GDN backend']))
            self.assertFalse(Path('/unused/kn-invalid').exists())

    def test_session_padding_and_optional_witness(self):
        bridge = (ROOT / 'runtime/gdn_kn_io.inc').read_text()
        native = (ROOT / 'runtime/native_io.inc').read_text()
        fpga = (ROOT / 'runtime/fpga.py').read_text()
        cli = (ROOT / 'tools/generate.py').read_text()
        self.assertIn('io.kn_phase=(warm||io.kn_padding_ready)?1:0;', bridge)
        self.assertIn('warm&&io.kn_witness_enabled', bridge)
        self.assertIn('q36_kn_set_witness', native)
        self.assertIn('set_kn_witness', fpga)
        self.assertIn('--gdn-kn-witness', cli)
        self.assertIn('board.set_kn_witness(args.gdn_kn_witness)', cli)

    def test_export_demo_refuses_engineering5_path(self):
        script = COMPILER / 'compiler/export_demo.py'
        self.assertIn('vhk158_text24_release_20261208', script.read_text())
        result = subprocess.run([sys.executable, '-I', str(script),
                                 '--demo', '/tmp/vhk158_text24_release_20261208'],
                                cwd=str(COMPILER), capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Refusing to overwrite', result.stderr)
        self.assertFalse(Path('/tmp/vhk158_text24_release_20261208/generated_gdn_kn').exists())


if __name__ == '__main__':
    unittest.main()
