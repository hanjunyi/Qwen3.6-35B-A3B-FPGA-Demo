# Created by hanjunyi
"""Host contracts for wave 19: per-category DMA timing, no failed coalesce path."""
from pathlib import Path
import sys
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Wave19Tests(unittest.TestCase):
    def test_category_counters_and_export(self):
        native = (ROOT / 'runtime/native_io.inc').read_text()
        api = (ROOT / 'runtime/fpga.py').read_text()
        cli = (ROOT / 'tools/generate.py').read_text()
        for text in ('IO_FEATURE_UP', 'IO_RESULT_READ', 'tag_calls[io_tag]',
                     'q36_io_breakdown', 'struct Q36IOTag'):
            self.assertIn(text, native)
        self.assertIn('def io_breakdown(self)', api)
        self.assertIn('expert_upload_s', api)
        self.assertIn("report['io_breakdown']=board.io_breakdown()", cli)
        self.assertTrue((ROOT / 'tools/profile_expert_io.py').exists())

    def test_failed_coalesce_path_not_reintroduced(self):
        for name in ('runtime/native_io.inc', 'runtime/fa_io.inc', 'runtime/fpga.py',
                     'tools/generate.py'):
            text = (ROOT / name).read_text()
            self.assertNotIn('dma_coalesce', text, name)
            self.assertNotIn('feature_multi', text, name)
        self.assertFalse((ROOT / 'tools/compare_expert_dma_coalesce.py').exists())

    def test_attribution(self):
        self.assertIn('Created by hanjunyi', (ROOT / 'tools/profile_expert_io.py').read_text()[:160])


if __name__ == '__main__':
    unittest.main()
