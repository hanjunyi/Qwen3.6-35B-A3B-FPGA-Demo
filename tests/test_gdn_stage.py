# Created by hanjunyi
"""No-hardware staged GDN graph, address and dispatch contracts."""
import hashlib
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
ROOT=Path(__file__).resolve().parents[1]


class StageContracts(unittest.TestCase):
    def test_graphs_fingerprints_and_aliases(self):
        manifest=json.loads((ROOT/'generated_gdn_fast/manifest_gdn_fast.json').read_text())
        self.assertEqual(len(manifest['graphs']),6)
        expected={'q36_gf_decay':[[1,4096,128],[1,4096,128]],
                  'q36_gf_read':[[1,1,128],[1,128,128]],
                  'q36_gf_delta':[[1,32,128]]*3,
                  'q36_gf_outer':[[1,128,1],[1,1,128]],
                  'q36_gf_update':[[1,4096,128]]*2,
                  'q36_gf_conv_silu':[[1,1,8192]]*4}
        for graph in manifest['graphs']:
            self.assertEqual([x['shape'] for x in graph['inputs']],expected[graph['name']])
            symbols=[x['symbol'] for x in graph['inputs']]
            self.assertEqual(len(symbols),len(set(symbols)))
            self.assertTrue(set(symbols).isdisjoint(x['symbol'] for x in graph['outputs']))
            data=(ROOT/'generated_gdn_fast'/graph['header']).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(),graph['sha256'])
            self.assertIn(b'model_run(',data)
            if graph['name'] in ('q36_gf_read','q36_gf_outer'):
                self.assertIn(b'kvcache2hbm_step',data)

    def test_scratch_regions_and_layout(self):
        # eachstate/head128rows*32bytes/port, same32headbanksasC.
        self.assertEqual(32*128*32,0x20000)
        self.assertLessEqual(0x0e620000+0x20000,0x0e640000)
        self.assertLessEqual(0x0e642000+1024,0x0e800000)
        self.assertLessEqual(0x0e800000+0x44000,0x0e900000)
        self.assertLessEqual(0x0ef00000+4096,0x0f000000)
        self.assertLessEqual(0x0f000000+40*0x42000,1<<28)

    def test_cpu_mode_rejects_staged_device_before_open(self):
        import subprocess
        run=subprocess.run([sys.executable,'-I',str(ROOT/'tools/generate.py'),
            '--no-mtp','--backend','cpu','--gdn-backend','c-full-stage','--output','/unused/stage-invalid'],capture_output=True,text=True)
        self.assertNotEqual(run.returncode,0)
        self.assertIn('requires FPGA',run.stderr)

if __name__=='__main__':unittest.main()
