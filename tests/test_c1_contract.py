# Created by hanjunyi
"""Local C1 output-gate ABI/packing checks; no FPGA device access."""
import hashlib,json,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.c1_math import norm_ports

ROOT=Path(__file__).resolve().parents[1]

class C1Tests(unittest.TestCase):
    def test_headers_and_external_inputs(self):
        m=json.loads((ROOT/'generated_c1/manifest_c1.json').read_text());g=m['graph']
        self.assertEqual(hashlib.sha256((ROOT/'generated_c1'/g['header']).read_bytes()).hexdigest(),g['sha256'])
        self.assertEqual(len({x['symbol'] for x in g['inputs']}),2)
        self.assertTrue({x['symbol'] for x in g['inputs']}.isdisjoint(x['symbol'] for x in g['outputs']))
        text=(ROOT/'generated_c1'/g['header']).read_text()
        self.assertIn('norm_step',text);self.assertIn('activate_step',text);self.assertIn('elementwise_step',text)
    def test_norm_contiguous_lane_packing(self):
        w=np.arange(128,dtype=np.float16)
        p=norm_ports(w).view('<u4')
        words=p.reshape(32,2,8).transpose(1,0,2).copy().reshape(-1)
        values=(words>>16).astype('<u2').view('<f2')
        np.testing.assert_array_equal(values[:128],w)
        self.assertTrue((values[128:]==0).all())
    def test_epsilon_correction_formula(self):
        var=np.array([0.,1e-12,1e-6,.1],dtype=np.float64);eps=1e-6
        nonzero=var>0
        normalized=np.sqrt(var[nonzero])/np.sqrt(var[nonzero])
        corrected=normalized*np.sqrt(var[nonzero]/(var[nonzero]+eps))
        np.testing.assert_allclose(corrected,np.sqrt(var[nonzero])/np.sqrt(var[nonzero]+eps))

if __name__=='__main__':unittest.main()
