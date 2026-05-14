"""Daemon eviction thread for ``DocCache``.

Idempotent: ``start_eviction()`` may be called any number of times; only
the first call spawns the thread. Daemon=True means the thread does not
block process exit. The sleep + sweep loop runs forever until the process
dies — there is no manual stop hook, by design.
"""

from __future__ import annotations

import threading
import time
import warnings

from hybrid_retrieval import config
from hybrid_retrieval.doc_cache import get_doc_cache


_THREAD: threading.Thread | None = None
_LOCK = threading.Lock()


def start_eviction() -> None:
    """Spawn the daemon sweep thread on first call. Safe to call repeatedly."""
    global _THREAD
    with _LOCK:
        if _THREAD is not None and _THREAD.is_alive():
            return
        _THREAD = threading.Thread(
            target=_sweep_loop,
            name="hybrid-cache-evictor",
            daemon=True,
        )
        _THREAD.start()


def _sweep_loop() -> None:
    cache = get_doc_cache()
    interval = max(30, config.CACHE_SWEEP_INTERVAL)
    ttl = max(60, config.CACHE_IDLE_TTL)
    while True:
        try:
            time.sleep(interval)
            cache.evict_idle(ttl)
        except Exception as exc:  # noqa: BLE001 — sweep loop must never die
            warnings.warn(f"[hybrid] sweep loop error: {exc}; continuing")
