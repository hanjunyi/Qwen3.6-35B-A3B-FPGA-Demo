# Created by hanjunyi
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.performance import throughput,format_phase

class PerformanceTests(unittest.TestCase):
    def test_rounding(self):
        self.assertEqual(format_phase('PREFILL',19,49.467),'PREFILL: 19 tokens, 49.467 s, 0.384 tokens/s, 2.604 s/token')
    def test_no_decode(self):
        self.assertIsNone(throughput(0,0))
        self.assertIn('N/A',format_phase('DECODE',0,0))
    def test_negative(self):
        with self.assertRaises(ValueError):throughput(1,-1)

if __name__=='__main__':unittest.main()
