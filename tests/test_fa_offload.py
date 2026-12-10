# Created by hanjunyi
"""Host contracts for the three NPU full-attention arithmetic offload graphs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.fa_offload import (GRAPH_NAMES, MAX_TOKEN, PEW_BYTES_PER_PORT,
    gate_rows, norm_rows, norm_rows_unpack, pack_norm_weight, pew_table,
    rope_pack, rope_unpack, verify_fa_offload_manifest)
from runtime.cpu_math import partial_rope


class FAOffloadTests(unittest.TestCase):
    def test_manifest_and_headers(self):
        m = verify_fa_offload_manifest()
        self.assertEqual(m['schema'], 'q36-fa-offload-v1')
        self.assertEqual(len(m['graphs']), 5)
        self.assertFalse(m['production_promoted'])
        self.assertEqual(m['heads']['logical_channels'], 256)
        for g in m['graphs']:
            h = ROOT / 'generated_fa_offload' / g['header']
            self.assertEqual(hashlib.sha256(h.read_bytes()).hexdigest(), g['sha256'])
            src = h.read_text()
            self.assertIn('static void model_run', src)
            self.assertIn('CSB_Write(device, 137', src)
        self.assertEqual([g['name'] for g in m['graphs']], list(GRAPH_NAMES))

    def test_generated_graphs_own_csr(self):
        bridge = (ROOT / 'runtime/fa_offload_io.inc').read_text()
        self.assertNotIn('CSB_Write(', bridge)
        for name in GRAPH_NAMES:
            self.assertIn(name + '_bind(', bridge)
        hal = (ROOT / 'runtime/fpga_hal.cpp').read_text()
        self.assertIn('#include "../generated_fa_offload/bindings_fa_offload.h"', hal)
        self.assertIn('#include "fa_offload_io.inc"', hal)
        for name in GRAPH_NAMES:
            src = (ROOT / 'generated_fa_offload' / (name + '.h')).read_text()
            self.assertIn('// Created by hanjunyi', src)

    def test_norm_layout_and_weight(self):
        rng = np.random.default_rng(5)
        x = rng.uniform(-.3, .3, (16, 256)).astype(np.float32)
        rows = norm_rows(x, 16).reshape(16, 512)
        self.assertTrue(np.array_equal(rows[:, :256], x))
        self.assertTrue(np.all(rows[:, 256:] == 0))
        self.assertTrue(np.allclose(norm_rows_unpack(norm_rows(x, 16), 16), x))
        gain = rng.uniform(-.05, .05, 256).astype(np.float32)
        plane = pack_norm_weight(gain)
        self.assertEqual(plane.shape, (32, 64))
        words = plane.view(np.uint32).reshape(32, 16)
        flat = words.reshape(32, 2, 8).transpose(1, 0, 2).reshape(512)
        got = (flat >> 16).astype(np.uint16).view(np.float16).astype(np.float32)
        self.assertTrue(np.allclose(got[:256], (gain + 1).astype(np.float16).astype(np.float32), atol=0))
        self.assertTrue(np.all(got[256:] == 1.0))

    def test_pew_table_matches_analytic_partial_rope(self):
        plane = pew_table(1)
        self.assertEqual(plane.shape, (8, PEW_BYTES_PER_PORT))
        values = plane.copy().view(np.float16).reshape(8, MAX_TOKEN, 16).transpose(1, 0, 2).reshape(MAX_TOKEN, 128)
        freq_index = np.arange(0, 64, 2, dtype=np.float32)
        for pos in (0, 1, 7, 33, 2047):
            freq = np.float32(pos) / (np.float32(1e7) ** (freq_index / np.float32(64)))
            self.assertTrue(np.allclose(values[pos, :64], np.tile(np.cos(freq), 2).astype(np.float16), atol=0))
            self.assertTrue(np.allclose(values[pos, 64:], np.tile(np.sin(freq), 2).astype(np.float16), atol=0))
        self.assertTrue(np.allclose(pew_table(-1).view(np.float16).reshape(8, MAX_TOKEN, 16)
                                   .transpose(1, 0, 2).reshape(MAX_TOKEN, 128)[:, 64:],
                                   -values[:, 64:], atol=0))

    def test_rope_permutation_roundtrip(self):
        rng = np.random.default_rng(11)
        for heads in (16, 2):
            x = rng.uniform(-.4, .4, (heads, 128)).astype(np.float32)
            packed = rope_pack(x, heads).reshape(heads, 128)
            self.assertTrue(np.allclose(packed[:, :32], x[:, :32]))
            self.assertTrue(np.allclose(packed[:, 64:96], x[:, 32:64]))
            self.assertTrue(np.all(packed[:, 32:64] == 0))
            self.assertTrue(np.all(packed[:, 96:] == 0))
            self.assertTrue(np.allclose(rope_unpack(packed.ravel(), x, heads).reshape(heads, 128), x))

    def test_gate_rows(self):
        rng = np.random.default_rng(3)
        x = rng.uniform(-1, 1, (16, 256)).astype(np.float32)
        rows = gate_rows(x).reshape(16, 512)
        self.assertTrue(np.allclose(rows[:, :256], x))
        self.assertTrue(np.all(rows[:, 256:] == 0))

    def test_cli_rejects_offload_without_device_attention(self):
        proc = subprocess.run([sys.executable, '-I', str(ROOT / 'tools/generate.py'),
                               '--backend', 'cpu', '--attention-backend', 'cpu',
                               '--fa-npu-offload', '--output', '/tmp/fa_offload_invalid_run'],
                              capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('--fa-npu-offload requires --attention-backend device', proc.stderr + proc.stdout)

    def test_default_switch_is_off(self):
        src = (ROOT / 'tools/generate.py').read_text()
        self.assertIn("'--fa-npu-offload',action=argparse.BooleanOptionalAction,default=False", src)
        self.assertIn("'fa_npu_offload':args.fa_npu_offload", src)


if __name__ == '__main__':
    unittest.main()
