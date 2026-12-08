# Created by hanjunyi
"""Speculative rejection restores exact GDN state/history and attention length."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.cpp_math import NativeGDN
from runtime.state_checkpoint import snapshot_mixer,restore_mixer


class StateTests(unittest.TestCase):
    def test_numpy_and_native_history_restore(self):
        assets=Assets();reference=assets.gdn(0)
        native=NativeGDN(reference.conv,np.log(reference.rate),reference.dt,reference.norm)
        rng=np.random.default_rng(41)
        inputs=[(rng.normal(0,.2,8192).astype(np.float32),rng.normal(0,.2,4096).astype(np.float32),
                 rng.normal(0,.1,32).astype(np.float32),rng.normal(0,.1,32).astype(np.float32)) for _ in range(3)]
        try:
            for mixer in [reference,native]:
                mixer.step(*inputs[0]);snapshot=snapshot_mixer(mixer)
                expected=mixer.step(*inputs[1]);state=mixer.state.copy()
                mixer.step(*inputs[2]);restore_mixer(mixer,snapshot)
                actual=mixer.step(*inputs[1])
                np.testing.assert_array_equal(expected,actual)
                np.testing.assert_array_equal(state,mixer.state)
                self.assertEqual(mixer.position,2)
        finally:native.close()

    def test_attention_tail_hidden_after_restore(self):
        attention=Assets().attention(3)
        rng=np.random.default_rng(42)
        items=[tuple(rng.normal(0,.1,n).astype(np.float32) for n in [8192,512,512]) for _ in range(3)]
        attention.step(*items[0]);snapshot=snapshot_mixer(attention)
        expected=attention.step(*items[1]);attention.step(*items[2]);restore_mixer(attention,snapshot)
        np.testing.assert_array_equal(expected,attention.step(*items[1]))

if __name__=='__main__':unittest.main()
