# Created by hanjunyi
"""MTP standalone assets, token/norm/graph and budget contracts; no devices."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.mtp_assets import MTPAssets,mtp_reservation
from runtime.mtp import MTPPredictor
ROOT=Path(__file__).resolve().parents[1]


class MTPContracts(unittest.TestCase):
    def test_complete_local_assets(self):
        mtp=MTPAssets(Assets())
        self.assertEqual(len(mtp.manifest['weights']),778)
        self.assertEqual(len(mtp.manifest['norms']),7)
        for name,item in mtp.manifest['weights'].items():
            self.assertEqual((mtp.root/item['path']).stat().st_size,32*item['bytes_per_port'])
        self.assertEqual((mtp.root/'experts_packed/BLOCK00.pack').stat().st_size,256*32*52224)
        self.assertEqual(mtp.manifest['weights']['mtp.fc']['chin'],4096)
        for name in mtp.manifest['norms']:
            self.assertTrue(np.isfinite(mtp.norm(name,256 if 'self_attn' in name else 2048)).all())
        _,base,end=mtp_reservation(mtp,0)
        self.assertGreater(end,base)
        self.assertEqual(end%4096,0)

    def test_all_row_graphs_no_gather(self):
        m=json.loads((ROOT/'generated_mtp/manifest_mtp.json').read_text())
        self.assertFalse(m['gather']);self.assertEqual(len(m['graphs']),18)
        for graph in m['graphs']:
            rows=int(graph['name'].rsplit('_',1)[1])
            self.assertEqual(graph['inputs'][0]['shape'],[1,rows,2048])
            self.assertEqual(graph['outputs'][0]['shape'][1],rows)
            self.assertNotEqual(graph['inputs'][0]['symbol'],graph['outputs'][0]['symbol'])

    def test_cli_default_two_and_explicit_disable(self):
        import subprocess
        # Reject an invalid step before allocating output or accessing devices.
        result=subprocess.run([sys.executable,'-I',str(ROOT/'tools/generate.py'),
            '--mtp-steps','0','--output','/unused/mtp-invalid'],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('--mtp-steps must be1..8',result.stderr)
        result=subprocess.run([sys.executable,'-I',str(ROOT/'tools/generate.py'),
            '--help'],capture_output=True,text=True,check=True)
        self.assertIn('--no-mtp',result.stdout)
        self.assertIn('default2',result.stdout)

    def test_budget_with_mtp_is_not_silently_downgraded(self):
        from runtime.linear import FPGALinear
        class Board:
            def upload(self,data,address):pass
        assets=Assets();mtp=MTPAssets(assets)
        with self.assertRaisesRegex(ValueError,'8..85'):
            FPGALinear(assets,Board(),slots=86,mtp_assets=mtp)
        provider=FPGALinear(assets,Board(),slots=85,mtp_assets=mtp)
        try:
            self.assertEqual(provider.max_slots,85)
            self.assertLessEqual(provider.layout['mtp_end'],0x0d000000)
            self.assertGreaterEqual(provider.layout['mtp_start'],provider.cache.end)
        finally:provider.close()

    def test_invalid_draft_position_is_rejected_before_compute(self):
        class Dummy:pass
        instance=MTPPredictor.__new__(MTPPredictor);instance.attention=Dummy();instance.attention.position=3
        with self.assertRaises(ValueError):instance.step(np.zeros(2048),1,4)

if __name__=='__main__':unittest.main()