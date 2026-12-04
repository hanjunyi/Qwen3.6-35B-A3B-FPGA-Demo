# Created by hanjunyi
"""Storage, cache I/O failure and grouped prefill equivalence tests."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.expert_store import ExpertStore
from runtime.expert_cache import ExpertCache
from runtime.linear import CPULinear
from runtime.model import Decoder


class FakeBoard:
    def __init__(self):self.memory={};self.fail=False
    def upload_aligned(self,data,address):
        if self.fail:raise IOError('injected DMA failure')
        self.memory[address]=data.copy()


class RuntimeTests(unittest.TestCase):
    def test_indexed_store_matches_source(self):
        assets=Assets();store=ExpertStore(assets,53248)
        try:
            records=store.read(0,[255,0,1])
            for rank,expert in enumerate([255,0,1]):
                expected=np.concatenate([assets.packed(f'block00.mlp.experts.{expert}.'+suffix,i,o)
                    for suffix,i,o in [('gate_proj',2048,512),('up_proj',2048,512),('down_proj',512,2048)]],axis=1)
                np.testing.assert_array_equal(records[:,rank,:52224],expected)
                self.assertTrue((records[:,rank,52224:]==0).all())
            self.assertGreater(store.stats['merged_reads'],0)
            self.assertEqual(store.stats['read_bytes'],3*32*52224)
        finally:store.close()

    def test_cache_atomic_tags(self):
        a=Assets();board=FakeBoard();cache=ExpertCache(a,board,0x4000000,slots=8)
        try:
            cache.load(0,list(range(8)))
            self.assertEqual(cache.policy.resident(0),list(range(8)))
            count=cache.store.stats['read_bytes']
            cache.load(0,list(range(8)))
            self.assertEqual(cache.store.stats['read_bytes'],count)
            board.fail=True
            with self.assertRaises(IOError):cache.load(0,list(range(8,16)))
            self.assertEqual(cache.policy.resident(0),list(range(8)))
            self.assertTrue(cache.poisoned)
            with self.assertRaises(RuntimeError):cache.load(0,list(range(8)))
        finally:cache.close()

    def test_grouped_cache_unique_and_policy(self):
        a=Assets();board=FakeBoard();cache=ExpertCache(a,board,0x4000000,slots=8)
        try:
            routes=[list(range(8)),list(range(4,12)),list(range(8))]
            expected=cache.policy.clone()
            for ids in routes:
                plan=expected.begin(0,ids);expected.commit(plan)
            executed=[]
            cache.prefill(0,routes,lambda e,address:executed.append(e))
            self.assertEqual(len(executed),12)
            self.assertEqual(set(executed),set(range(12)))
            self.assertEqual(cache.policy.layers[0],expected.layers[0])
            self.assertEqual(cache.stats['prefill_unique_experts'],12)
        finally:cache.close()

    def test_shared_resident_partition(self):
        from runtime.linear import FPGALinear
        class Board(FakeBoard):
            def upload(self,data,address):pass
        a=Assets();provider=FPGALinear(a,Board(),slots=24)
        try:
            self.assertIn('block00.mlp.shared_expert.gate_proj',provider.resident)
            self.assertIn('block39.mlp.shared_expert.down_proj',provider.resident)
            self.assertIn('lm_head',provider.resident)
            self.assertFalse(any('.experts.' in name for name in provider.resident))
            self.assertLess(provider.layout['resident_end'],provider.layout['expert_cache_base']+1)
            self.assertLess(provider.layout['cache_end'],0x0d000000)
            self.assertEqual(provider.cache.slots,24)
        finally:provider.close()

    def test_grouped_cpu_prefill_exact(self):
        a=Assets();serial=Decoder(a,CPULinear(a),[0,1,2,3]);grouped=Decoder(a,CPULinear(a),[0,1,2,3])
        for token in [108386,3837]:expected=serial.step_hidden(token)
        actual=grouped.prefill([108386,3837])
        np.testing.assert_array_equal(actual,expected)
        for layer in [0,1,2]:np.testing.assert_array_equal(grouped.mixers[layer].state,serial.mixers[layer].state)
        follow_serial=serial.step_hidden(3709);follow_grouped=grouped.step_hidden(3709)
        np.testing.assert_array_equal(follow_grouped,follow_serial)

if __name__=='__main__':unittest.main()
