# Created by hanjunyi
import sys,time,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.cpp_math import NativeGDN
from runtime.cpu_math import GDN


class NativeTests(unittest.TestCase):
    def test_sequence_state_and_reset(self):
        rng=np.random.default_rng(7)
        c=rng.normal(0,.2,(8192,4)).astype(np.float32);a=rng.normal(-2,.1,32).astype(np.float32)
        d=rng.normal(-1,.1,32).astype(np.float32);n=rng.normal(1,.1,128).astype(np.float32)
        ref=GDN(c,a,d,n);native=NativeGDN(c,a,d,n)
        try:
            for token in range(16):
                raw=rng.normal(0,.2,8192).astype(np.float16);z=rng.normal(0,.2,4096).astype(np.float16)
                aa=rng.normal(0,.1,32).astype(np.float16);bb=rng.normal(0,.1,32).astype(np.float16)
                expected=ref.step(raw,z,aa,bb);actual=native.step(raw,z,aa,bb)
                np.testing.assert_allclose(actual,expected,atol=3e-6,rtol=2e-4)
                np.testing.assert_allclose(native.state,ref.state,atol=3e-7,rtol=3e-4)
            native.reset();self.assertEqual(native.position,0);self.assertFalse(native.state.any())
        finally:native.close()

if __name__=='__main__':unittest.main()
