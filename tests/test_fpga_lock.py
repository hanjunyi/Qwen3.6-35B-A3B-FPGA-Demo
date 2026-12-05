# Created by hanjunyi
"""Exercise real Linux flock on temporary files, never on the FPGA device."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.fpga_lock import acquire_fpga_lock, FPGAInUseError, live_lock_owners

HOLDER = '''
import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDONLY)
fcntl.flock(fd, fcntl.LOCK_EX)
print('ready', flush=True)
sys.stdin.readline()
os.close(fd)
'''


class LockTests(unittest.TestCase):
    def holder(self, path):
        child = subprocess.Popen([sys.executable, '-I', '-c', HOLDER, str(path)],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True)
        self.assertEqual(child.stdout.readline().strip(), 'ready')
        return child

    def stop(self, child):
        if child.poll() is None:
            child.stdin.write('\n')
            child.stdin.flush()
        child.wait(timeout=5)
        child.stdin.close()
        child.stdout.close()
        child.stderr.close()

    def test_live_owner_and_busy_error(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'lock'
            path.write_text('99999999 stale PID, not the owner\n')
            child = self.holder(path)
            fd = os.open(path, os.O_RDONLY)
            try:
                self.assertIn(child.pid, [pid for pid, _ in live_lock_owners(fd)])
                with self.assertRaises(FPGAInUseError) as raised:
                    acquire_fpga_lock(path=str(path))
                self.assertIn(f'PID {child.pid}', str(raised.exception))
                self.assertIn('inference has not started', str(raised.exception))
            finally:
                os.close(fd)
                self.stop(child)
            acquired = acquire_fpga_lock(path=str(path))
            os.close(acquired)
            self.assertTrue(path.exists())

    def test_wait_until_release(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'lock'
            path.touch()
            child = self.holder(path)
            def release():
                child.stdin.write('\n')
                child.stdin.flush()
            timer = threading.Timer(0.2, release)
            timer.start()
            try:
                fd = acquire_fpga_lock(wait_seconds=3, path=str(path))
                os.close(fd)
            finally:
                timer.join()
                self.stop(child)

    def test_wait_validation(self):
        for invalid in [-1, float('nan'), float('inf'), 3601]:
            with self.assertRaises(ValueError):
                acquire_fpga_lock(wait_seconds=invalid)

    def test_missing_file_created(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'lock'
            fd = acquire_fpga_lock(path=str(path))
            os.close(fd)
            self.assertTrue(path.exists())


if __name__ == '__main__':
    unittest.main()
