# Created by hanjunyi
"""Routing BN bits, graph aliases, cache synchronous group lifetime: host only."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.moe_bn import bn_chunk,scaled_route_gains,RoutingBN,BN_BASE,BN_TEMP,BN_RECORD,BN_ENTRIES
from runtime.assets import Assets
from runtime.expert_cache import ExpertCache
ROOT=Path(__file__).resolve().parents[1]


class RemainingTests(unittest.TestCase):
    def test_lookup_is_exact_positive_half_bit_mapping(self):
        for first,count in [(0,1024),(0x3c00,1),(8000,25)]:
            words=bn_chunk(first,count).view('<u4').reshape(count,64)
            np.testing.assert_array_equal(words[:,0],np.arange(first,first+count,dtype=np.uint32)<<16)
            self.assertTrue((words==words[:,:1]).all())
        class Board:
            def __init__(self):self.uploads=[]
            def upload(self,data,address):self.uploads.append((address,data.copy()))
        b=Board();lut=RoutingBN(b)
        self.assertEqual(sum(x.nbytes for a,x in b.uploads),32*BN_ENTRIES*BN_RECORD)
        address=lut.addresses(np.array([0,.5,1,2],dtype='<f2'))
        np.testing.assert_array_equal(address[:3],BN_BASE+np.array([0,0x3800,0x3c00],np.uint64)*256)
        self.assertEqual(address[3],BN_TEMP+3*256)
        self.assertLess(BN_BASE+BN_ENTRIES*BN_RECORD,BN_TEMP)
        from runtime.layout import identity_bn
        for channels in [32,256,512,1024,2048,4096,8192,248320]:
            bn_start=0x0d100000+channels*4
            self.assertLessEqual(bn_start+identity_bn(channels).nbytes//32,BN_BASE)
        self.assertLessEqual(BN_TEMP+128*BN_RECORD,0x0d800000)

    def test_gain_quantization_is_explicit_and_bounded(self):
        w=np.full(9,.125,np.float32);w[-1]=1
        f=np.exp2(np.arange(9)-4).astype(np.float32)
        np.testing.assert_array_equal(scaled_route_gains(w,f),(w.astype(np.float16).astype(np.float32)/f).astype(np.float16))
        with self.assertRaises(ValueError):scaled_route_gains(w,np.zeros(9))

    def test_device_add_external_inputs_do_not_alias(self):
        m=json.loads((ROOT/'generated_moe/manifest_moe.json').read_text())
        g=m['graphs'][0]
        self.assertNotEqual(g['inputs'][0]['symbol'],g['inputs'][1]['symbol'])
        self.assertNotIn(g['outputs'][0]['symbol'],[x['symbol'] for x in g['inputs']])
        self.assertLess(0x0ed01000+128,0x0ee00000)

    def test_cache_groups_finish_before_overwrite_and_failure_poison(self):
        class Board:
            def upload_aligned(self,data,address):pass
        cache=ExpertCache(Assets(),Board(),0x04000000,slots=8)
        try:
            cache.load(0,list(range(8)))
            before=list(cache.policy.resident(0));seen=[]
            def execute(records):
                # Initial resident consumers run before replacement publishing.
                seen.extend(e for e,a in records)
                self.assertEqual(cache.policy.resident(0),before)
            cache.prefill(0,[list(range(8)),list(range(4,12))],None,execute_many=execute)
            self.assertEqual(set(seen),set(range(12)));self.assertEqual(len(seen),12)
            old=cache.policy.resident(0).copy()
            def fail(records):raise RuntimeError('compute failure')
            with self.assertRaises(RuntimeError):cache.prefill(0,[list(range(12,20))],None,execute_many=fail)
            self.assertEqual(cache.policy.resident(0),old);self.assertTrue(cache.poisoned)
        finally:cache.close()

if __name__=='__main__':unittest.main()
