"""Keeping the computer awake (Windows) while a background task needs it."""

import ctypes
import sys

# flags of SetThreadExecutionState (Windows API)
ES_CONTINUOUS = 0x80000000  # the state lasts until changed again (by the same thread)
ES_SYSTEM_REQUIRED = 0x00000001  # no sleep (the display may still turn off)


def keep_awake(on: bool) -> bool:
    """Keep Windows from going to sleep while on (until called with off, by the same thread: the state belongs to the
    calling thread, and ends with it); False where not supported (other systems) or refused.
    """
    if sys.platform != 'win32':
        return False
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
    return ctypes.windll.kernel32.SetThreadExecutionState(flags) != 0
