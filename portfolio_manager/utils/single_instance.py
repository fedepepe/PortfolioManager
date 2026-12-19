"""At most one running copy of a background process: it holds a lock on a file while it runs; the system releases
the lock when the process ends, however it ends.
"""

import os
import sys
from contextlib import contextmanager


class AlreadyRunning(Exception):
    """Another process holds the lock."""


@contextmanager
def single_instance(path: str):
    """Hold the lock of the file (created if missing) while in the block; AlreadyRunning if another process holds it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    handle = open(path, 'a+')  # noqa: SIM115 (kept open while the lock is held)
    try:
        try:
            _lock(handle)
        except OSError:
            raise AlreadyRunning(path) from None
        try:
            yield
        finally:
            _unlock(handle)
    finally:
        handle.close()


if sys.platform == 'win32':
    import msvcrt

    def _lock(handle):
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # the first byte, without waiting

    def _unlock(handle):
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(handle):
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(handle):
        fcntl.flock(handle, fcntl.LOCK_UN)
