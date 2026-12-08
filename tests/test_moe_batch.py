# Created by hanjunyi
"""Host-only native MoE pack and unchanged arithmetic-boundary regression."""
import ctypes as C
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.layout import pack_feature
from runtime.linear import FPGALinear
from runtime.cpu_math import silu
ROOT=Path(__file__).resolve().parents[1]


class BatchTests(unittest.TestCase):
    def test_native_pack_matches_individual_feature_concat(self):
        lib=C.CDLL(str(ROOT/'build/fpga_hal.so'))
        lib.q36_test_moe_pack.argtypes=[C.POINTER(C.c_float),C.c_int,C.c_int,C.POINTER(C.c_uint16)]
        rng=np.random.default_rng(15)
        for count,channels in [(9,512),(9,1024),(9,2048),(128,2048)]:
            x=rng.normal(size=(count,channels)).astype(np.float32)
            got=np.empty((32,count*((channels+511)//512)*16),dtype=np.uint16)
            lib.q36_test_moe_pack(x.ctypes.data_as(C.POINTER(C.c_float)),count,channels,
                                  got.ctypes.data_as(C.POINTER(C.c_uint16)))
            expected=np.concatenate([pack_feature(row).reshape(32,-1) for row in x],axis=1).view(np.uint16)
            np.testing.assert_array_equal(got,expected)

    def test_native_rejects_invalid_calls_without_touching_board(self):
        lib=C.CDLL(str(ROOT/'build/fpga_hal.so'))
        for name in ('q36_moe_gate_up_batch','q36_moe_down_batch'):
            fn=getattr(lib,name);fn.restype=C.c_int
            # Null handles reject before any upload/MMIO. No device is opened.
            if name.endswith('gate_up_batch'):
                self.assertEqual(fn(None,None,None,None,0,0,0,None),-1)
            else:self.assertEqual(fn(None,None,None,None,129,0,None),-1)

    def test_batch_keeps_scaling_rounding_and_activation(self):
        rng=np.random.default_rng(1)
        gates=rng.normal(size=(9,2,512)).astype(np.float16).astype(np.float32)
        down=rng.normal(size=(9,2048)).astype(np.float16).astype(np.float32)
        for common in [True,False]:
            x=rng.normal(size=(9,2048)).astype(np.float32)
            class Board:
                def moe_gate_up_batch(self,inputs,params,common_input):
                    self.inputs=inputs.copy();return gates.copy()
                def moe_down_batch(self,products,params):
                    self.products=products.copy();return down.copy()
            obj=FPGALinear.__new__(FPGALinear);obj.board=Board();obj.stats={'calls':0}
            obj._weight=lambda *args:0;obj._bn=lambda *args:0
            inputs=x[0] if common else x
            actual=obj.expert_batch(inputs,['test']*9,common_input=common)
            expected=[];products=[]
            for rank in range(9):
                data,factor=obj._scaled(x[0] if common else x[rank])
                pair=(gates[rank]/factor).astype(np.float16).astype(np.float32)
                product=silu(pair[0])*pair[1]
                product,dfactor=obj._scaled(product);products.append(product)
                expected.append((down[rank]/dfactor).astype(np.float16).astype(np.float32))
            np.testing.assert_array_equal(actual,np.stack(expected))
            np.testing.assert_array_equal(obj.board.products,np.stack(products))

    def test_grouped_host_batch_preserves_routes_states_and_rank_order(self):
        from runtime.assets import Assets
        from runtime.linear import CPULinear
        from runtime.model import Decoder
        class BatchCPU(CPULinear):
            def expert_batch(self,inputs,prefixes,common_input=False):
                rows=[inputs]*len(prefixes) if common_input else inputs
                results=[]
                for row,p in zip(rows,prefixes):
                    gate,up=self.group('qwen36_moe_gate_up',row,
                        [(p+'.gate_proj',2048,512),(p+'.up_proj',2048,512)])
                    results.append(self(p+'.down_proj',silu(gate)*up,512,2048))
                return np.stack(results)
            def prefill_expert_groups(self,layer,routes,execute_many):
                execute_many([(e,None) for e in sorted({int(e) for row in routes for e in row})])
        assets=Assets()
        serial=Decoder(assets,CPULinear(assets),[0,1])
        batch=Decoder(assets,BatchCPU(assets),[0,1],moe_backend='batch',moe_prefill_groups=True)
        for token in [108386,3837]:expected=serial.step_hidden(token)
        actual=batch.prefill([108386,3837])
        np.testing.assert_array_equal(actual,expected)
        self.assertEqual(serial.last_routes,batch.last_routes)
        for layer in [0,1]:np.testing.assert_array_equal(serial.mixers[layer].state,batch.mixers[layer].state)
        np.testing.assert_array_equal(serial.step_hidden(3709),batch.step_hidden(3709))
        with self.assertRaises(ValueError):batch.prefill([108386]*129)

    def test_new_cli_rejects_incompatible_cpu_mode_before_device_open(self):
        import subprocess
        result=subprocess.run([sys.executable,'-I',str(ROOT/'tools/generate.py'),
            '--no-mtp','--backend','cpu','--moe-backend','batch','--output','/unused/moe-invalid'],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('Batch MoE requires FPGA native I/O',result.stderr)

if __name__=='__main__':unittest.main()
