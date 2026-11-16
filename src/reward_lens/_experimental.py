"""One warning per process for a piece of reward-lens whose results no held-out run has checked.

The forecasting pieces below say "Experimental" in their docstrings, which nobody running them
reads. Constructing one now also emits an `ExperimentalWarning`, once per process and piece, so a
caller sees it at run time without a flood of repeats in a training loop.
"""

from __future__ import annotations

import threading
import warnings


class ExperimentalWarning(UserWarning):
    """A piece of reward-lens whose results no held-out run has checked was used."""


_warned: set[str] = set()
_lock = threading.Lock()


def warn_once(name: str, reason: str) -> None:
    """Warn that `name` is experimental, the first time this process uses it, and never again."""
    with _lock:
        if name in _warned:
            return
        _warned.add(name)
    warnings.warn(f"{name} is experimental: {reason}", ExperimentalWarning, stacklevel=3)
