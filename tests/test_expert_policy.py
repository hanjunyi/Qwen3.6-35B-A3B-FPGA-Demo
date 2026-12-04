# Created by hanjunyi
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.expert_policy import ExpertPolicy


class PolicyTests(unittest.TestCase):
    def test_hits_and_isolation(self):
        p=ExpertPolicy();a=p.begin(0,range(248,256));p.commit(a)
        b=p.begin(0,range(248,256));self.assertEqual(b.hits,8);p.commit(b)
        c=p.begin(1,range(248,256));self.assertEqual(c.hits,0);p.abort(c)
    def test_abort(self):
        p=ExpertPolicy();before=p.resident(0);a=p.begin(0,range(8));p.abort(a)
        self.assertEqual(p.resident(0),before);self.assertEqual(p.layers[0]['requests'],0)
    def test_pinned_lru(self):
        p=ExpertPolicy(slots=8,kind='lru');a=p.begin(0,range(8));p.commit(a)
        a=p.begin(0,[0,1,2,3,8,9,10,11]);self.assertEqual(a.hits,4)
        self.assertEqual(set(a.candidate['tags']),{0,1,2,3,8,9,10,11});p.commit(a)
    def test_bypass_and_decay(self):
        p=ExpertPolicy(slots=8,kind='lfu')
        for _ in range(5):a=p.begin(0,range(8));p.commit(a)
        a=p.begin(0,range(8,16));self.assertEqual(a.bypasses,8)
        self.assertEqual(a.candidate['tags'],list(range(8)));p.commit(a)
        q=ExpertPolicy(slots=8,kind='decay_lfu',horizon=2)
        for _ in range(2):a=q.begin(0,range(8));q.commit(a)
        a=q.begin(0,range(8,16));self.assertEqual(a.evictions,8);q.commit(a)
    def test_window(self):
        p=ExpertPolicy(slots=16,kind='window_lfu',horizon=1)
        for ids in [range(8),range(8,16)]:a=p.begin(0,ids);p.commit(a)
        self.assertEqual(p.layers[0]['freq'][:8],[0]*8)
    def test_validation(self):
        p=ExpertPolicy()
        with self.assertRaises(ValueError):p.begin(0,[256]+list(range(7)))
        with self.assertRaises(ValueError):p.begin(0,[0]*8)
        a=p.begin(0,range(8))
        with self.assertRaises(ValueError):p.begin(0,range(8))
        p.abort(a)

if __name__=='__main__':unittest.main()
