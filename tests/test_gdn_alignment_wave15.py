# Created by hanjunyi
"""Host contracts for wave 15: per-window K padding audit and GDN/KV tickets."""
from pathlib import Path
import sys
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.ticket_audit import audit_tickets


class Wave15Tests(unittest.TestCase):
    def test_window_counters_wired_through_native_api(self):
        native = (ROOT / 'runtime/native_io.inc').read_text()
        kn = (ROOT / 'runtime/gdn_kn_io.inc').read_text()
        api = (ROOT / 'runtime/fpga.py').read_text()
        self.assertIn('kn_witness_windows', native)
        self.assertIn('kn_witness_failed_windows', native)
        self.assertIn('counts[6]=io.kn_witness_windows;counts[7]=io.kn_witness_failed_windows;', native)
        self.assertIn('++io.kn_witness_windows;', kn)
        self.assertIn('io.kn_witness_failed_windows+=failed;', kn)
        self.assertIn("'witness_windows','witness_failed_windows'", api)
        self.assertIn('(C.c_uint64*8)()', api)

    def test_ticket_report_in_cli_and_kn_report(self):
        cli = (ROOT / 'tools/generate.py').read_text()
        self.assertIn("report['gdn_tickets']=model.ticket_report()", cli)
        self.assertIn("report['gdn_kn']['tickets']=report['gdn_tickets']", cli)
        self.assertTrue((ROOT / 'tools/verify_gdn_tickets.py').exists())

    def test_ticket_audit_detects_chronology_gap(self):
        base = {'generation': 0, 'kind': 'prefill_layer', 'layer': 0,
                'gdn_backend': 'numpy', 'attention_backend': 'cpu'}
        good = [dict(base, sequence=i, start=i * 4, count=4) for i in range(3)]
        self.assertTrue(audit_tickets(good, 0)['chronology_ok'])
        bad = [dict(base, sequence=i, start=i * 4, count=4) for i in range(3)]
        bad[2]['start'] = 99
        result = audit_tickets(bad, 0)
        self.assertFalse(result['chronology_ok'])
        self.assertTrue(any('chronology gap' in p for p in result['problems']))

    def test_run_report_records_speed_conditions(self):
        cli = (ROOT / 'tools/generate.py').read_text()
        for field in ("'gdn_backend':args.gdn_backend", "'gdn_kn_witness':args.gdn_kn_witness",
                      "'expert_slots':args.expert_slots", "'prefill_chunk':args.prefill_chunk",
                      "'mtp':args.mtp"):
            self.assertIn(field, cli)

    def test_new_files_attribution(self):
        for name in ('runtime/ticket_audit.py', 'tools/verify_gdn_tickets.py'):
            self.assertIn('Created by hanjunyi', (ROOT / name).read_text()[:160], name)


if __name__ == '__main__':
    unittest.main()
