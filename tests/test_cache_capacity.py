# Created by hanjunyi
"""Validate default/max expert slot budgets without accessing the FPGA."""
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.assets import Assets
from runtime.expert_cache import ExpertCache

class Board:pass
class CapacityTests(unittest.TestCase):
    def test_24_86_and_reject87(self):
        a=Assets();cursor=0x00100000
        for name,info in a.manifest['weights'].items():
            if '.experts.' in name or '.conv1d' in name or '.shared_expert_gate' in name:continue
            cursor=(cursor+4095)//4096*4096;cursor+=info['bytes_per_port']
        base=(cursor+4095)//4096*4096
        for slots in [24,86]:
            c=ExpertCache(a,Board(),base,slots=slots)
            try:self.assertLessEqual(c.end,0x0d000000)
            finally:c.close()
        with self.assertRaises(MemoryError):ExpertCache(a,Board(),base,slots=87)

if __name__=='__main__':unittest.main()
