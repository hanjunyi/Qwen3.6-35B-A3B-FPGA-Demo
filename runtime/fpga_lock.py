# Created by hanjunyi
"""Shared FPGA flock with live owner diagnostics, never stale PID-file guesses."""
import errno
import fcntl
import math
import os
from pathlib import Path
import sys
import time

LOCK_PATH = '/tmp/moe_flow_xdma0.lock'


class FPGAInUseError(RuntimeError):
    """Another process owns the shared FPGA lock; no hardware was accessed."""


def live_lock_owners(fd, proc_root=Path('/proc')):
    """Match the open lock inode to kernel flock records, not lock-file text."""
    proc_root = Path(proc_root)
    stat = os.fstat(fd)
    owners = []
    try:
        records = (proc_root / 'locks').read_text().splitlines()
    except OSError:
        return owners
    for record in records:
        fields = record.split()
        # Kernel records: number, FLOCK, ADVISORY, WRITE, pid, maj:min:inode...
        if len(fields) < 6 or fields[1] != 'FLOCK':
            continue
        try:
            major, minor, inode = fields[5].split(':')
            matches = (int(major, 16), int(minor, 16), int(inode)) == (
                os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino)
            pid = int(fields[4])
        except (ValueError, IndexError):
            continue
        if not matches or pid <= 0:
            continue
        process = proc_root / str(pid)
        try:
            raw = (process / 'cmdline').read_bytes()
            # Never print control characters read from another process's argv.
            command = ' '.join(raw.decode(errors='replace').replace('\0', ' ').split())
            command = ''.join(ch if ch.isprintable() else '?' for ch in command)[:500]
        except OSError:
            command = ''
        if not command:
            try:
                command = (process / 'comm').read_text().strip()
            except OSError:
                command = '(command unavailable)'
        owners.append((pid, command))
    return owners


def busy_message(fd):
    owners = live_lock_owners(fd)
    if owners:
        description = '; '.join(f'PID {pid}: {command}' for pid, command in owners)
    else:
        description = 'kernel owner PID unavailable (permissions or process state changed)'
    return (
        f'FPGA xdma0 is busy: {description}. '
        'Another process holds the shared FPGA lock; inference has not started. '
        'Wait for that task to finish, or use --fpga-wait-seconds 120. '
        'Do not delete the lock file or run concurrent inference.'
    )


def acquire_fpga_lock(wait_seconds=0, path=LOCK_PATH):
    wait_seconds = float(wait_seconds)
    if not math.isfinite(wait_seconds) or not 0 <= wait_seconds <= 3600:
        raise ValueError('FPGA wait timeout must be finite and between 0 and 3600 seconds')
    fd = -1
    try:
        try:
            # Linux flock permits LOCK_EX with a read-only FD, needed for the
            # shared lock owned by a different account. Never chmod that file.
            fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        except FileNotFoundError:
            try:
                fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL |
                             os.O_CLOEXEC | os.O_NOFOLLOW, 0o666)
            except FileExistsError:
                fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        deadline = time.monotonic() + wait_seconds
        announced = False
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES):
                    raise
                message = busy_message(fd)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise FPGAInUseError(message) from None
                if not announced:
                    print(f'{message}\nWaiting up to {wait_seconds:.3f} s for the FPGA lock...',
                          file=sys.stderr, flush=True)
                    announced = True
                time.sleep(min(0.2, remaining))
    except BaseException:
        if fd >= 0:
            os.close(fd)
        raise
