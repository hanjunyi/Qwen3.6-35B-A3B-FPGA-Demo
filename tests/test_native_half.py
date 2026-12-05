# Created by hanjunyi
import ctypes as C
from pathlib import Path
import unittest
import numpy as np

class HalfTests(unittest.TestCase):
    def test_all_half_bitpatterns(self):
        lib=C.CDLL(str(Path(__file__).resolve().parents[1]/'build/fpga_hal.so'))
        lib.q36_test_half_unpack.argtypes=[C.POINTER(C.c_uint16),C.POINTER(C.c_float),C.c_size_t]
        lib.q36_test_half_pack.argtypes=[C.POINTER(C.c_float),C.POINTER(C.c_uint16),C.c_size_t]
        bits=np.arange(65536,dtype=np.uint16);out=np.empty(65536,dtype=np.float32)
        lib.q36_test_half_unpack(bits.ctypes.data_as(C.POINTER(C.c_uint16)),out.ctypes.data_as(C.POINTER(C.c_float)),bits.size)
        expected=bits.view(np.float16).astype(np.float32)
        np.testing.assert_array_equal(out,expected)
        restored=np.empty(bits.size,dtype=np.uint16)
        lib.q36_test_half_pack(out.ctypes.data_as(C.POINTER(C.c_float)),restored.ctypes.data_as(C.POINTER(C.c_uint16)),bits.size)
        finite=~np.isnan(expected);np.testing.assert_array_equal(restored[finite],bits[finite])
    def test_float32_rounding(self):
        lib=C.CDLL(str(Path(__file__).resolve().parents[1]/'build/fpga_hal.so'))
        lib.q36_test_half_pack.argtypes=[C.POINTER(C.c_float),C.POINTER(C.c_uint16),C.c_size_t]
        rng=np.random.default_rng(3);x=rng.normal(0,100,50000).astype(np.float32)
        out=np.empty(x.size,dtype=np.uint16)
        lib.q36_test_half_pack(x.ctypes.data_as(C.POINTER(C.c_float)),out.ctypes.data_as(C.POINTER(C.c_uint16)),x.size)
        np.testing.assert_array_equal(out,x.astype(np.float16).view(np.uint16))

if __name__=='__main__':unittest.main()
