"""Process-wide cache of ``DocEmbeddings`` keyed by ``(doc_id, signature)``.

Why signature: the user can re-run ``run_pipeline.py`` against the same PDF
and expect re-indexed content. ``doc_id`` alone wouldn't notice. We mirror
``lib.cache.pdf_signature`` (size + mtime) so a re-index invalidates the
cached vectors and the next query rebuilds.

Concurrency: ``RLock`` for everything that touches the cache dict.
``get_or_build`` is atomic — two threads asking for the same doc-id at the
same time will share one build instead of racing two encoders.
"""

from __future__ import annotations

import os
import threading
import time
import warnings
from typing import Any

from hybrid_retrieval import config
from hybrid_retrieval.embedder import DocEmbeddings, build_doc_embeddings


_CACHE_LOCK = threading.RLock()
_CACHE: "DocCache | None" = None


def get_doc_cache() -> "DocCache":
    """Return the process-singleton cache. Creates on first call."""
    global _CACHE
    with _CACHE_LOCK:
        if _CACHE is None:
            _CACHE = DocCache()
        return _CACHE


def _signature(pdf_path: str | None) -> tuple[int, float] | None:
    """``(size, mtime)`` for a PDF, or None when the path is unknown.

    The cache is best-effort about staleness — if the user can't tell us
    which PDF underlies the doc_id, we just won't auto-invalidate.
    """
    if not pdf_path or not os.path.exists(pdf_path):
        return None
    try:
        st = os.stat(pdf_path)
        return (int(st.st_size), float(st.st_mtime))
    except OSError:
        return None


class DocCache:
    """Bounded LRU cache of ``DocEmbeddings`` with idle eviction.

    Both bounds fire:
      • ``CACHE_MAX_DOCS`` — drop the least-recently-used doc when the cache
        grows beyond this (prevents memory explosion in corpus mode).
      • ``CACHE_IDLE_TTL`` — daemon thread (``cleanup.start_eviction``) calls
        ``evict_idle()`` periodically and drops docs idle longer than the TTL.
    """

    def __init__(self) -> None:
        self._items: dict[str, DocEmbeddings] = {}
        self._build_locks: dict[str, threading.Lock] = {}
        self._lock = threading.RLock()

    def get_or_build(
        self,
        doc_id: str,
        pages_dir: str,
        tables_dir: str,
        images_dir: str,
        pdf_path: str | None = None,
        verbose: bool = False,
    ) -> DocEmbeddings:
        sig = _signature(pdf_path)

        # Cheap path: cache hit AND signature still matches.
        with self._lock:
            existing = self._items.get(doc_id)
            if existing is not None:
                if existing.pdf_signature is None or existing.pdf_signature == sig:
                    existing.last_access = time.time()
                    return existing
                # Stale — drop and rebuild below.
                del self._items[doc_id]
                if verbose:
                    print(f"[hybrid] cache invalidated for {doc_id!r} "
                          f"(pdf signature changed)")

            # Per-doc build lock so two threads asking for the same doc at the
            # same time don't both encode. Cache lock is held only briefly.
            build_lock = self._build_locks.setdefault(doc_id, threading.Lock())

        with build_lock:
            with self._lock:
                # Re-check inside the build lock — another thread may have
                # finished while we were waiting.
                existing = self._items.get(doc_id)
                if existing is not None and (
                    existing.pdf_signature is None or existing.pdf_signature == sig
                ):
                    existing.last_access = time.time()
                    return existing

            doc = build_doc_embeddings(
                doc_id=doc_id,
                pages_dir=pages_dir,
                tables_dir=tables_dir,
                images_dir=images_dir,
                pdf_signature=sig,
                verbose=verbose,
            )

            with self._lock:
                self._items[doc_id] = doc
                self._enforce_lru_locked()

        return doc

    # ── Eviction ────────────────────────────────────────────────────────────

    def evict_idle(self, ttl_s: int) -> int:
        """Drop entries idle longer than ``ttl_s``. Returns count evicted."""
        cutoff = time.time() - ttl_s
        evicted = 0
        with self._lock:
            for doc_id in list(self._items.keys()):
                if self._items[doc_id].last_access < cutoff:
                    del self._items[doc_id]
                    evicted += 1
        if evicted:
            warnings.warn(f"[hybrid] evicted {evicted} idle doc(s) from cache")
        return evicted

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "doc_count": len(self._items),
                "doc_ids":   sorted(self._items.keys()),
                "total_text_vectors":  sum(d.text_vector_count for d in self._items.values()),
                "total_image_vectors": sum(d.image_vector_count for d in self._items.values()),
            }

    def _enforce_lru_locked(self) -> None:
        """Caller must hold ``self._lock``. Drops the LRU doc(s) above the cap."""
        while len(self._items) > config.CACHE_MAX_DOCS:
            lru_id = min(self._items, key=lambda k: self._items[k].last_access)
            del self._items[lru_id]
            warnings.warn(f"[hybrid] LRU-evicted {lru_id!r} "
                          f"(cap={config.CACHE_MAX_DOCS})")
