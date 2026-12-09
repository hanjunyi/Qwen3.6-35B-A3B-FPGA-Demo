# Created by hanjunyi
"""Host-only contracts for the portable zero-padding/narrow-port alignment.

No FPGA device is opened. This checks the port-count rule, session padding
lifecycle, invalidation, witness, diagnostic switches and A/B tool contracts.
"""
import ctypes as C
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ZeroPaddingContracts(unittest.TestCase):
    def test_active_port_rule(self):
        lib = C.CDLL(str(ROOT / 'build/fpga_hal.so'))
        lib.q36_active_ports_probe.argtypes = [C.c_int]
        lib.q36_active_ports_probe.restype = C.c_int
        expected = {1: 1, 15: 1, 16: 1, 17: 2, 32: 2, 33: 3,
                    128: 8, 512: 32, 2048: 32, 8192: 32, 248320: 32}
        for channels, ports in expected.items():
            self.assertEqual(lib.q36_active_ports_probe(channels), ports)

    def test_session_padding_lifecycle_and_invalidation(self):
        native = (ROOT / 'runtime/native_io.inc').read_text()
        for text in ['struct ZeroWindow', 'invalidate_zero_windows',
                     'q36_ensure_zero_padding', 'zero_init_active',
                     'Narrow zero padding witness failed',
                     'q36_zero_stats', 'q36_set_zero_narrow',
                     'q36_active_ports_probe']:
            self.assertIn(text, native)
        self.assertIn('if(ports<32)q36_ensure_zero_padding(io,local,n,ports);', native)
        self.assertIn('io.zero_skipped_writes+=32-ports;', native)
        self.assertIn('io.zero_skipped_reads+=32-ports;', native)
        self.assertIn('if(io.zero_narrow_enabled)', native)
        # Every write transfer invalidates overlapping padding generations.
        self.assertIn('if(write)invalidate_zero_windows(address,n);', native)
        self.assertGreaterEqual(native.count('if(write)invalidate_zero_windows(address,n);'), 2)

    def test_diagnostic_switches_and_reports(self):
        hal = (ROOT / 'runtime/fpga_hal.cpp').read_text()
        api = (ROOT / 'runtime/fpga.py').read_text()
        cli = (ROOT / 'tools/generate.py').read_text()
        for text in ['q36_set_start_guard_us', 'q36_start_guard_us = 100',
                     'std::chrono::microseconds(q36_start_guard_us)',
                     'q36_set_start_guard_mode', 'q36_wait_done_clear',
                     'q36_start_guard_mode = 0']:
            self.assertIn(text, hal)
        for text in ['def zero_padding_stats', 'def set_zero_narrow', 'def set_start_guard_us',
                     'def set_start_guard_mode']:
            self.assertIn(text, api)
        for text in ['--gdn-zero-narrow-off', '--start-guard-us', '--start-guard-mode',
                     "report['zero_padding']", "report['gdn_kn']['zero_padding']"]:
            self.assertIn(text, cli)
        self.assertIn("'start_guard_mode':args.start_guard_mode", cli)
        self.assertIn("board.set_start_guard_mode(args.start_guard_mode)", cli)
        guard = (ROOT / 'tools/compare_start_guard.py').read_text()
        self.assertIn("choices=['fixed','adaptive']", guard)
        self.assertIn("board.set_start_guard_mode('fixed')", guard)

    def test_ab_tools_use_same_board_and_finite_wait(self):
        for name in ['compare_gdn_zero_padding.py', 'compare_start_guard.py']:
            text = (ROOT / 'tools' / name).read_text()
            self.assertIn('Created by hanjunyi', text[:120])
            self.assertIn('FPGAInUseError', text)
            self.assertIn('wait_seconds=args.wait_seconds', text)
            self.assertIn('hidden_exact', text)
            self.assertIn('state_exact', text)
            self.assertIn('launches_equal', text)
            self.assertNotIn('kill', text)
            self.assertNotIn('LOCK_PATH', text)
        narrow = (ROOT / 'tools/compare_gdn_zero_padding.py').read_text()
        self.assertIn('run_arm(board, provider, assets, tokens, False, args.backend)', narrow)
        self.assertIn('run_arm(board, provider, assets, tokens, True, args.backend)', narrow)
        guard = (ROOT / 'tools/compare_start_guard.py').read_text()
        self.assertIn('run_arm(board, provider, assets, tokens, 100, args.backend)', guard)
        self.assertIn('board.set_start_guard_us(100)', guard)


if __name__ == '__main__':
    unittest.main()
