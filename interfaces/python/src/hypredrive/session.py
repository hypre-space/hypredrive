"""Process-wide hypredrive runtime lifecycle.

The first driver initializes hypredrive and registers an exit hook. Finalization
closes live drivers before releasing hypredrive and any MPI runtime initialized
by this binding. Applications that own MPI should finalize hypredrive first.
"""

from __future__ import annotations

import atexit
import threading

from . import _core

_lock = threading.Lock()
_initialized = False


def initialize() -> None:
    """Initialize the hypredrive runtime if it has not been initialized yet.

    Safe to call multiple times. The first invocation registers an
    ``atexit`` hook so the runtime is torn down even if the user forgets
    to call :func:`finalize` explicitly.
    """
    global _initialized
    with _lock:
        if _initialized:
            return
        _core._initialize()
        _initialized = True
        atexit.unregister(finalize)
        atexit.register(finalize)


def finalize() -> None:
    """Tear down the hypredrive runtime. Safe to call multiple times."""
    global _initialized
    with _lock:
        if not _initialized:
            return
        _core._finalize()
        _initialized = False


def is_initialized() -> bool:
    """Return ``True`` between :func:`initialize` and :func:`finalize`."""
    return _initialized
