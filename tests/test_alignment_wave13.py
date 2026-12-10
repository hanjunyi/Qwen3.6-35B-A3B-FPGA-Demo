# Created by hanjunyi
"""Host contracts for wave 13: flush start fence default, cumulative cache
candidate and NPU MoE merge. No board access, no asset/packed/runs listings."""
import hashlib
import json
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.fa_cumulative import LAYOUTS, pack_cache_plane, verify_fa_cumulative_manifest
from runtime.moe_merge import verify_moe_merge_manifest


class Wave13Tests(unittest.TestCase):
    def test_only_posted_write_readback_fence(self):
        hal = (ROOT / 'runtime/fpga_hal.cpp').read_text()
        cli = (ROOT / 'tools/generate.py').read_text()
        self.assertIn('q36_posted_write_flush(h, ', hal)
        for text in ('q36_start_guard_us', 'q36_start_guard_mode', 'q36_wait_done_clear'):
            self.assertNotIn(text, hal)
        self.assertIn("'start_fence':'posted_write_readback'", cli)
        self.assertNotIn('--start-guard', cli)
        self.assertTrue((ROOT / 'tools/probe_start_fence.py').exists())

    def test_cumulative_manifest_and_graph(self):
        m = verify_fa_cumulative_manifest()
        self.assertEqual(m['schema'], 'q36-fa-cumulative-v1')
        self.assertFalse(m['production_promoted'])
        self.assertEqual(m['cache']['shape'], [2, 2048, 128])
        path = ROOT / 'generated_fa_cumulative' / m['graph']['header']
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), m['graph']['sha256'])
        header = path.read_text()
        self.assertEqual(header.count('static void mvm_f16xf16_step_'), 4)
        self.assertIn('static void softmax_step_4', header)
        self.assertNotIn('kvcache2hbm_step', header)
        bridge = (ROOT / 'runtime/fa_cumulative_io.inc').read_text()
        self.assertIn('q36_fa_cumulative_bind(', bridge)
        self.assertNotIn('CSB_Write(', bridge)
        self.assertTrue((ROOT / 'tools/compare_fa_cumulative.py').exists())

    def test_cache_plane_layouts_are_bijective(self):
        a = np.zeros((2, 2048, 128), dtype=np.float32)
        a[1, 3, 7], a[0, 1000, 127] = 1.25, -0.5
        proven = pack_cache_plane(a, 'cache_engine_stride2')
        self.assertEqual(proven.shape, (524288,))
        self.assertEqual(np.count_nonzero(proven), 2)
        self.assertIn(1.25, proven)
        self.assertIn(-0.5, proven)
        # Other layouts are retained failed candidates; they need not be bijective.
        for layout in LAYOUTS:
            self.assertEqual(pack_cache_plane(a, layout).shape, (524288,))

    def test_moe_merge_manifest_and_wiring(self):
        m = verify_moe_merge_manifest()
        self.assertEqual(m['schema'], 'q36-moe-merge-v1')
        self.assertFalse(m['production_promoted'])
        header = (ROOT / 'generated_moe_merge' / m['graph']['header']).read_text()
        self.assertNotIn('static void activate_step_', header)
        self.assertEqual(header.count('static void elementwise_step_'), 3)
        self.assertIn('scalar_sigmoid', (ROOT / 'generated_moe_merge/manifest_moe_merge.json').read_text())
        cli = (ROOT / 'tools/generate.py').read_text()
        model = (ROOT / 'runtime/model.py').read_text()
        bridge = (ROOT / 'runtime/moe_merge_io.inc').read_text()
        self.assertIn("'--moe-npu-merge',action=argparse.BooleanOptionalAction,default=False", cli)
        self.assertIn("'moe_npu_merge':args.moe_npu_merge", cli)
        self.assertIn('self.merge.apply(hidden,routed,shared,scalar)', model)
        self.assertIn('q36_moe_merge_bind(', bridge)
        self.assertNotIn('CSB_Write(', bridge)

    def test_cache_preload_is_diagnostic_only(self):
        bridge = (ROOT / 'runtime/fa_io.inc').read_text()
        cli = (ROOT / 'tools/generate.py').read_text()
        self.assertIn('q36_fa_cache_preload', bridge)
        self.assertNotIn('q36_fa_cache_preload', cli)
        self.assertTrue((ROOT / 'tools/probe_fa_cache_layout.py').exists())

    def test_wave14_diagnostics_and_production_bridge(self):
        bridge = (ROOT / 'runtime/fa_io.inc').read_text()
        hal = (ROOT / 'runtime/fpga_hal.cpp').read_text()
        self.assertIn('q36_fa_full_bind(h,token,last_token,hbm,runtime,hbm_cache);', bridge)
        self.assertIn('q36_fa_slot_bind(h,slot,token,last_token,hbm,runtime);', bridge)
        self.assertIn('q36_fa_batch_io(', bridge)
        self.assertIn('q36_fa_cache_dump_plane(', (ROOT / 'runtime/fa_cumulative_io.inc').read_text())
        self.assertIn('../generated_fa_slots/bindings_fa_slots.h', hal)
        for name in ['tools/compare_fa_slots.py', 'tools/compare_fa_batch.py',
                     'tools/probe_fa_cache_mapping2.py', 'tools/diagnose_fa_steps.py',
                     'runtime/fa_batch.py']:
            self.assertIn('Created by hanjunyi', (ROOT / name).read_text()[:160], name)
        self.assertTrue((ROOT / 'generated_fa_slots/manifest_fa_slots.json').exists())

    def test_new_files_attribution(self):
        files = ['runtime/fa_cumulative.py', 'runtime/fa_cumulative_io.inc',
                 'runtime/moe_merge.py', 'runtime/moe_merge_io.inc',
                 'tools/probe_start_fence.py', 'tools/probe_fa_cache_layout.py',
                 'tools/compare_fa_cumulative.py', 'tools/compare_moe_merge.py']
        for name in files:
            self.assertIn('Created by hanjunyi', (ROOT / name).read_text()[:160], name)


if __name__ == '__main__':
    unittest.main()
