# Created by hanjunyi
"""Host contracts for wave 29: compiler-derived router feature reuse."""
import json
import sys
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Wave29Tests(unittest.TestCase):
    def test_compiler_derived_binding_matches_generated_graph(self):
        manifest = json.loads((ROOT / 'generated_feature_reuse/manifest_feature_reuse.json').read_text())
        self.assertEqual(manifest['schema'], 'q36-feature-reuse-v1')
        self.assertEqual(manifest['pipeline'], 'adr -> infer_type -> backend.build -> get_source')
        graphs = json.loads((ROOT / 'generated/model_manifest.json').read_text())['subgraphs']
        router = [g for g in graphs if g['name'] == 'qwen36_linear_2048_256'][0]
        self.assertEqual(manifest['feature'], router['inputs'][0])
        self.assertEqual(manifest['output'], router['outputs'][0])
        header = (ROOT / 'generated_feature_reuse/q36_feature_reuse.h').read_text()
        self.assertIn(f'#define Q36_ROUTER_FEATURE_ADDR 0x{manifest["feature"]["address"]:09x}ull', header)
        self.assertIn('Q36_ROUTER_FEATURE_BYTES_PER_PORT 128', header)
        hal = (ROOT / 'runtime/fpga_hal.cpp').read_text()
        self.assertIn('#include "../generated_feature_reuse/q36_feature_reuse.h"', hal)
        from runtime.moe_resident import verify_feature_reuse_manifest
        self.assertEqual(verify_feature_reuse_manifest(), router['inputs'][0]['address'])

    def test_native_and_cli_contract(self):
        io = (ROOT / 'runtime/moe_resident_io.inc').read_text()
        py = (ROOT / 'runtime/moe_resident.py').read_text()
        cli = (ROOT / 'tools/generate.py').read_text()
        self.assertIn('int reuse_input,uint64_t reuse_addr)', io)
        self.assertIn('reuse_addr!=Q36_ROUTER_FEATURE_ADDR', io)
        self.assertIn('input_base=Q36_ROUTER_FEATURE_ADDR;', io)
        self.assertIn('C.c_int, C.c_uint64]', py)
        self.assertIn('1 if (self.reuse and common_input) else 0', py)
        self.assertIn("'--moe-resident-reuse',action=argparse.BooleanOptionalAction,default=True", cli)
        self.assertIn("'moe_resident_reuse':args.moe_resident_reuse", cli)
        self.assertIn('resident_reuse=args.moe_resident_reuse', cli)

    @unittest.skipUnless(all((ROOT / f'runs/reuse_r{i}_on/run.json').exists()
                             for i in (1, 2, 3)), 'wave29 board evidence not in this checkout')
    def test_three_paired_rounds_and_mtp_exactness(self):
        off, on = [], []
        for i in (1, 2, 3):
            a = json.loads((ROOT / f'runs/reuse_r{i}_off/run.json').read_text())
            b = json.loads((ROOT / f'runs/reuse_r{i}_on/run.json').read_text())
            self.assertEqual(a['generated_ids'], b['generated_ids'])
            self.assertEqual(a['text'], b['text'])
            self.assertFalse(a['optimization']['moe_resident_reuse'])
            self.assertTrue(b['optimization']['moe_resident_reuse'])
            self.assertEqual(a['board_stats']['dma_calls'] - b['board_stats']['dma_calls'], 28160)
            off.append(a['decode_tokens_per_s']); on.append(b['decode_tokens_per_s'])
        self.assertGreater(sum(on) / 3 / (sum(off) / 3), 1.02)
        a = json.loads((ROOT / 'runs/reuse_mtp_off/run.json').read_text())
        b = json.loads((ROOT / 'runs/reuse_mtp_smoke/run.json').read_text())
        self.assertEqual(a['generated_ids'], b['generated_ids'])
        self.assertEqual(a['mtp']['acceptance_rate'], b['mtp']['acceptance_rate'])
        self.assertTrue((ROOT / 'WAVE29_FEATURE_REUSE.md').exists())


if __name__ == '__main__':
    unittest.main()
