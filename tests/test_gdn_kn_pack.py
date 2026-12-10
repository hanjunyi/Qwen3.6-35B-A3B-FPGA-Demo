# Created by hanjunyi
"""Host-only contracts for the K-narrow control template and CSR burst bridge.

No FPGA device is opened. The previous per-port packing loop is kept as a
native diagnostic reference so the optimized image can be checked byte for
byte before any board run.
"""
import ctypes as C
from pathlib import Path
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONTROL_BYTES = 0x44000
TAIL_OFFSET = 0x20000
TAIL_BYTES = 0x4000
K_OFFSET = TAIL_OFFSET + TAIL_BYTES
SCRATCH_BYTES = CONTROL_BYTES + TAIL_OFFSET + 4096
PTR = C.POINTER(C.c_float)


class KNPacking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = C.CDLL(str(ROOT / 'build/fpga_hal.so'))
        for name in ('q36_kn_pack_control', 'q36_kn_pack_control_reference'):
            fn = getattr(cls.lib, name)
            fn.restype = C.c_int
        cls.lib.q36_kn_pack_control.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int,
                                                PTR, PTR, PTR, PTR, PTR]
        cls.lib.q36_kn_pack_control_reference.argtypes = [C.c_void_p, C.c_int,
                                                          PTR, PTR, PTR, PTR, PTR]

    def _inputs(self, seed):
        rng = np.random.default_rng(seed)
        def flat(n):
            return np.ascontiguousarray(rng.uniform(-1., 1., n).astype(np.float32))
        return (flat(4096), flat(4096), flat(4096), flat(32), flat(32))

    def _pointer(self, array):
        return array.ctypes.data_as(PTR)

    def test_control_image_bit_exact_for_cold_and_warm_ports(self):
        query, key, value, alpha, beta = self._inputs(20261209)
        args = [self._pointer(x) for x in (query, key, value, alpha, beta)]
        for cold in (True, False):
            for port in range(8):
                reference = (C.c_uint8 * SCRATCH_BYTES)()
                optimized = (C.c_uint8 * SCRATCH_BYTES)()
                # A nonzero host K-column makes the warm "untouched" region visible.
                C.memset(C.byref(optimized, K_OFFSET), 0xA5, CONTROL_BYTES - K_OFFSET)
                full = int(cold or port == 0)
                self.assertEqual(self.lib.q36_kn_pack_control_reference(reference, port, *args), 0)
                self.assertEqual(self.lib.q36_kn_pack_control(
                    optimized, port, full, int(port == 0), *args), 0)
                want = bytes(reference)[:CONTROL_BYTES]
                got = bytes(optimized)[:CONTROL_BYTES]
                if not cold and port != 0:
                    # Warm non-K ports transfer only the contiguous nonK prefix;
                    # the stale host K-column must not be rewritten.
                    self.assertEqual(got[:K_OFFSET], want[:K_OFFSET])
                    self.assertEqual(got[K_OFFSET:],
                                     bytes([0xA5]) * (CONTROL_BYTES - K_OFFSET))
                else:
                    self.assertEqual(got, want, f'cold={cold} port={port}')

    def test_alpha_broadcast_template_and_tail(self):
        query, key, value, alpha, beta = self._inputs(7)
        args = [self._pointer(x) for x in (query, key, value, alpha, beta)]
        image = (C.c_uint8 * SCRATCH_BYTES)()
        self.assertEqual(self.lib.q36_kn_pack_control(image, 0, 1, 1, *args), 0)
        halves = np.frombuffer(bytes(image)[:CONTROL_BYTES], dtype=np.uint16)
        self.lib.q36_test_half_pack.restype = None
        scalar = np.zeros(32, dtype=np.uint16)
        self.lib.q36_test_half_pack(alpha.ctypes.data_as(PTR),
                                    scalar.ctypes.data_as(C.POINTER(C.c_uint16)), 32)
        for head in range(32):
            block = halves[head * 2048:(head + 1) * 2048]
            self.assertTrue(np.all(block == scalar[head]))
        # K-column lane0 carries key; all other lanes stay positive zero.
        k = halves[K_OFFSET // 2:]
        self.assertEqual(int(np.count_nonzero(k.reshape(32, 128, 16)[:, :, 1:])), 0)
        self.assertGreater(int(np.count_nonzero(k.reshape(32, 128, 16)[:, :, 0])), 0)

    def test_packing_diagnostic_timing(self):
        query, key, value, alpha, beta = self._inputs(3)
        args = [self._pointer(x) for x in (query, key, value, alpha, beta)]
        a = (C.c_uint8 * SCRATCH_BYTES)()
        b = (C.c_uint8 * SCRATCH_BYTES)()
        repeats = 40
        started = time.perf_counter()
        for _ in range(repeats):
            for port in range(8):
                self.lib.q36_kn_pack_control_reference(a, port, *args)
        slow = time.perf_counter() - started
        started = time.perf_counter()
        for _ in range(repeats):
            for port in range(8):
                self.lib.q36_kn_pack_control(b, port, int(port == 0), int(port == 0), *args)
        fast = time.perf_counter() - started
        print(f'pack 8 ports: reference {slow:.4f}s, template {fast:.4f}s, '
              f'ratio {slow / max(fast, 1e-9):.2f}x', flush=True)
        self.assertGreater(slow, 0.)


class KNBurstContract(unittest.TestCase):
    def test_mvm_burst_tool_and_switch(self):
        hal = (ROOT / 'runtime/fpga_hal.cpp').read_text()
        api = (ROOT / 'runtime/fpga.py').read_text()
        cli = (ROOT / 'tools/generate.py').read_text()
        tool = (ROOT / 'tools/compare_gdn_mvm_burst.py').read_text()
        self.assertIn('q36_mvm_burst_enabled = true', hal)
        self.assertIn('q36_set_mvm_burst', hal)
        self.assertIn('def set_mvm_burst', api)
        self.assertIn("'mvm_burst_calls'", api)
        self.assertIn('--gdn-kn-expand-mvm-burst', cli)
        self.assertIn("'mvm_csr_burst'", cli)
        self.assertIn('Created by hanjunyi', tool[:120])
        self.assertIn('board.set_mvm_burst(burst)', tool)
        self.assertIn('csr_stats', tool)

    def test_control_template_is_the_inference_path(self):
        bridge = (ROOT / 'runtime/gdn_kn_io.inc').read_text()
        self.assertIn('if(q36_kn_pack_control(io.buffer,port,int(full),int(port==0),', bridge)
        self.assertIn('io.reserve(KN_CONTROL_BYTES+KN_TAIL_OFFSET+4096);', bridge)
        self.assertIn('io.transfer_at(true,uint64_t(port)*(1ull<<28)+KN_CONTROL,KN_NONK_BYTES,0);', bridge)
        # The old per-port conversion loop must exist only in the diagnostic reference.
        inference = bridge[:bridge.index('extern "C" int q36_kn_recurrent')]
        self.assertEqual(inference.count('halves[head*2048+row*16+lane]=q36_half(alpha[head]);'), 1)

    def test_burst_diagnostic_switch_contract(self):
        hal = (ROOT / 'runtime/fpga_hal.cpp').read_text()
        api = (ROOT / 'runtime/fpga.py').read_text()
        cli = (ROOT / 'tools/generate.py').read_text()
        tool = (ROOT / 'tools/compare_gdn_kn_burst.py').read_text()
        self.assertIn('q36_set_csb_burst', hal)
        self.assertIn('q36_csr_stats', hal)
        self.assertIn('CSB_Write(ref, base + i, words[i]);', hal)
        self.assertIn('def set_csb_burst', api)
        self.assertIn('def csr_stats', api)
        self.assertIn('--gdn-kn-expand-burst', cli)
        self.assertIn('board.set_csb_burst(not args.gdn_kn_expand_burst)', cli)
        self.assertIn('run_arm(board, provider, assets, tokens, False)', tool)
        self.assertIn('run_arm(board, provider, assets, tokens, True)', tool)
        for path in (ROOT / 'tools/compare_gdn_kn_burst.py', ROOT / 'tests/test_gdn_kn_pack.py'):
            self.assertIn('Created by hanjunyi', path.read_text()[:120])

    def test_generated_burst_matches_native_bridge(self):
        hal = (ROOT / 'runtime/fpga_hal.cpp').read_text()
        bridge = (ROOT / 'runtime/gdn_kn_io.inc').read_text()
        experimental = (ROOT / 'runtime/gdn_km_io.inc').read_text()
        self.assertIn('extern "C" void CSB_Write_Burst_16', hal)
        self.assertIn('extern "C" void CSB_Write_Burst_33', hal)
        self.assertIn('q36_set_mvm_burst', hal)
        self.assertIn('q36_mvm_burst_enabled = true', hal)
        self.assertIn('if (!h || base != 130)', hal)
        self.assertIn('h->regs[base + i] = words[i]', hal)
        self.assertIn('q36_posted_write_flush(h, ', hal)
        self.assertNotIn('q36_start_guard_us', hal)
        self.assertNotIn('q36_wait_done_clear', hal)
        burst = hal[hal.index('extern "C" void CSB_Write_Burst_16'):]
        burst = burst[:burst.index('// Generated csb_burst MVM graphs')]
        self.assertNotIn('pwrite', burst)
        self.assertNotIn('CSB burst short write', burst.replace(
            '("CSB burst short write")', ''))  # comment may document the old failure
        self.assertIn('Q36ActiveDevice active(h)', bridge)
        self.assertIn('Q36ActiveDevice active(h)', experimental)
        calls = []
        for header in sorted((ROOT / 'generated_gdn_kn').glob('q36_kn_*.h')):
            for line in header.read_text().splitlines():
                if 'CSB_Write_Burst_16(' in line:
                    calls.append((header.name, line.strip()))
        self.assertEqual({name for name, _ in calls},
                         {'q36_kn_read.h', 'q36_kn_outer.h'})
        mvm_calls = []
        for header in sorted((ROOT / 'generated_gdn_kn').glob('q36_kn_*.h')):
            for line in header.read_text().splitlines():
                if 'CSB_Write_Burst_33(' in line:
                    mvm_calls.append((header.name, line.strip()))
        self.assertEqual({name for name, _ in mvm_calls},
                         {'q36_kn_read.h', 'q36_kn_outer.h'})
        for _, line in mvm_calls:
            body = line[line.index('CSB_Write_Burst_33(') + len('CSB_Write_Burst_33('):]
            self.assertTrue(body.startswith('2,'))
            self.assertEqual(body.count(',') + 1, 34)  # base + 33 registers
        for _, line in calls:
            body = line[line.index('CSB_Write_Burst_16(') + len('CSB_Write_Burst_16('):]
            self.assertTrue(body.startswith('130,'))
            self.assertEqual(body.count(',') + 1, 17)  # base + 16 registers


if __name__ == '__main__':
    unittest.main()
