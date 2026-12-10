# Created by hanjunyi
"""Host-only contracts for experimental multi-head prediction/query graphs."""
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
COMPILER = ROOT.parent / 'Qwen3.6-35B-A3B-Compiler'


class KMContracts(unittest.TestCase):
    def test_manifest_and_generated_graph(self):
        from runtime.gdn_km import verify_km_manifest
        manifest = verify_km_manifest()
        graph = manifest['graphs'][0]
        self.assertEqual(manifest['schema'], 'q36-gdn-km-v2')
        self.assertEqual(len(manifest['graphs']), 3)
        self.assertEqual(manifest['expected_read_starts'], 33)
        self.assertEqual([x['shape'] for x in graph['inputs']], [[32, 1, 128], [32, 128, 128]])
        self.assertEqual(graph['outputs'][0]['shape'], [32, 1, 128])

    def test_no_handwritten_csr_or_imported_artifacts(self):
        for rel in ['runtime/gdn_km_io.inc', 'runtime/gdn_km.py',
                    'script/only_hbm/qwen36_gdn_km_stage.py']:
            path = (COMPILER / rel) if rel.startswith('script/') else (ROOT / rel)
            text = path.read_text()
            self.assertIn('Created by hanjunyi', text[:120])
            self.assertNotIn('CSB_Write(', text)
            self.assertNotIn('regs[', text)
            for forbidden in ['vhk158_text24', 'FROZEN_AUX', '.elf', 'R139', 'qdma_transport',
                              '192.168.50.50']:
                self.assertNotIn(forbidden, text)
        hal = (ROOT / 'runtime/fpga_hal.cpp').read_text()
        self.assertIn('generated_gdn_km/bindings_gdn_km.h', hal)
        self.assertIn('gdn_km_io.inc', hal)
        self.assertIn('q36_posted_write_flush(h, ', hal)
        self.assertNotIn('q36_start_guard_us', hal)
        self.assertNotIn('q36_wait_done_clear', hal)

    def test_cli_guards(self):
        cli = (ROOT / 'tools/generate.py').read_text()
        self.assertIn("'c-k-multihead'", cli)
        for extra in [['--no-mtp', '--backend', 'cpu'],
                      ['--no-mtp', '--backend', 'fpga', '--python-io'],
                      []]:
            command = [sys.executable, '-I', str(ROOT / 'tools/generate.py'),
                       '--gdn-backend', 'c-k-multihead', '--output', '/unused/km-invalid', *extra]
            result = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(any(word in result.stderr for word in
                                ['requires --no-mtp', 'FPGA native I/O', 'Device GDN backend']))
            self.assertFalse(Path('/unused/km-invalid').exists())


if __name__ == '__main__':
    unittest.main()
