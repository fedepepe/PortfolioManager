"""The step an account update is at (e.g. 'Downloading transactions…'), shown on the Portfolio page while it runs, and
the duration of each step in the log (e.g. 'Update of Portfolio CHF: Downloading transactions… 14.2 s').

The updates run one at a time (dashboard.data_service.update_account): one current step is enough. The steps reported
outside an update (e.g. the benchmark recomputed after a change) are neither shown nor logged.
"""

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_update: str | None = None  # the account being updated (None between updates)
_step: str | None = None
_step_started = 0.0


def _end_step(now: float):
    # log the duration of the current step of the update (the lock held)
    if _update is not None and _step is not None:
        logger.info('Update of %s: %s %.1f s', _update, _step, now - _step_started)


def report_step(label: str):
    """The update is now at this step (the previous one ends: its duration is logged)."""
    global _step, _step_started
    with _lock:
        if _update is None:  # outside an update
            return
        now = time.monotonic()
        _end_step(now)
        _step, _step_started = label, now


def current_step() -> str | None:
    """The step of the running update (None between updates)."""
    with _lock:
        return _step


@contextmanager
def tracking_steps(account_name: str) -> Iterator[None]:
    """Track the steps of the update of an account: none before it starts nor after it ends; at its end, the duration
    of its last step and of the whole update are logged.
    """
    global _update, _step
    started = time.monotonic()
    with _lock:
        _update, _step = account_name, None
    outcome = 'failed'
    try:
        yield
        outcome = 'done'
    finally:
        with _lock:
            now = time.monotonic()
            _end_step(now)
            logger.info('Update of %s %s in %.1f s', account_name, outcome, now - started)
            _update, _step = None, None
