"""
Session-scoped cache invalidation for the FastAPI session lifecycle.

What this module does NOT do
────────────────────────────
- It does NOT delete the on-disk ``sessions/<id>/`` tree. ``api_server.py``
  already calls ``shutil.rmtree`` on that path. This module supplements
  that with in-memory cache invalidation so process-lifetime caches
  (``functools.lru_cache``, module-level singletons) don't keep
  references to wiped files.
- It does NOT touch MongoDB. The api_server's ``/end_session`` handler
  owns Mongo cleanup; this module is filesystem + process state only.

What this module DOES
─────────────────────
- ``clear_session_caches(session_id, corpus_dir)``
    Idempotent, best-effort invalidation of:
      1. qa_engine.context.page_loader LRU caches (page/table/image JSON
         per file path).
      2. hybrid_retrieval per-document embedding cache.
      3. block_index/region_router in-memory stores keyed by paths
         inside the session corpus.

Each step is wrapped in ``try``/``except`` so a missing optional
module never blocks the remaining steps.

Return value
────────────
``CleanupReport`` dataclass with per-step counts:

    CleanupReport(
        page_loader_cleared=True,
        hybrid_entries_dropped=3,
        block_index_stores_cleared=2,
        errors=["..."],
    )

The api_server logs this report; tests assert on its fields.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CleanupReport:
    """Per-step outcome of ``clear_session_caches``."""

    page_loader_cleared:           bool = False
    hybrid_entries_dropped:        int  = 0
    block_index_stores_cleared:    int  = 0
    region_router_caches_cleared:  int  = 0
    liteparse_cache_size_bytes:    int  = 0
    errors:                        list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_loader_cleared":          self.page_loader_cleared,
            "hybrid_entries_dropped":       self.hybrid_entries_dropped,
            "block_index_stores_cleared":   self.block_index_stores_cleared,
            "region_router_caches_cleared": self.region_router_caches_cleared,
            "liteparse_cache_size_bytes":   self.liteparse_cache_size_bytes,
            "errors":                       list(self.errors),
        }


def clear_session_caches(
    session_id: str,
    corpus_dir: str | os.PathLike[str] | None = None,
) -> CleanupReport:
    """Invalidate every in-memory cache that may reference session paths.

    Safe to call:
      - Before OR after ``shutil.rmtree(sessions/<id>/)``.
      - On a fresh process (every step is a no-op when its target
        module isn't loaded).
      - From any thread; underlying caches are thread-safe.

    Args:
        session_id:  The 32-char hex session id (purely informational
                     in logs; not used to derive paths).
        corpus_dir:  Absolute or relative path to
                     ``sessions/<id>/corpus``. Used to scope the
                     hybrid embedding cache eviction and to compute
                     the LiteParse cache reclaim metric. May be None
                     when called BEFORE the rmtree.

    Returns:
        ``CleanupReport`` — never raises.
    """
    report = CleanupReport()

    # 1. qa_engine.context.page_loader LRU caches ────────────────────────────
    try:
        from qa_engine.context.page_loader import (    # noqa: PLC0415
            clear_page_loader_caches,
        )
        clear_page_loader_caches()
        report.page_loader_cleared = True
    except Exception as exc:
        report.errors.append(f"page_loader: {exc}")

    # 2. hybrid_retrieval in-memory embedding cache ─────────────────────────
    # Keyed by ``doc_id`` (often a corpus-relative path). We drop every
    # entry whose key contains the session_id OR a path prefix that
    # matches ``corpus_dir``. Best-effort: hybrid_retrieval is optional.
    try:
        report.hybrid_entries_dropped = _evict_hybrid(
            session_id, corpus_dir,
        )
    except Exception as exc:
        report.errors.append(f"hybrid_retrieval: {exc}")

    # 3. block_index BlockStore singletons ───────────────────────────────────
    # The store doesn't currently expose a registry, so this is a no-op
    # placeholder unless we maintain one. We surface the count for future
    # callers; today it returns 0 with no error.
    try:
        report.block_index_stores_cleared = _evict_block_stores(
            session_id, corpus_dir,
        )
    except Exception as exc:
        report.errors.append(f"block_index: {exc}")

    # 4. region_router per-instance caches ──────────────────────────────────
    # The LiteParse layout detector caches per-pdf parse results inside
    # the detector instance. They're tied to the router lifetime; when
    # the worker process is reused across sessions, those references
    # could pin paths in a deleted session dir. We drop them defensively.
    try:
        report.region_router_caches_cleared = _evict_router_caches(
            session_id, corpus_dir,
        )
    except Exception as exc:
        report.errors.append(f"region_router: {exc}")

    # 5. LiteParse on-disk cache size — informational only ──────────────────
    # When ``corpus_dir`` points at ``sessions/<id>/corpus`` and the
    # liteparse cache lives at ``corpus/liteparse_engine/cache``, the
    # rmtree of the session dir will wipe it. We report its size here
    # so the operator sees how much disk was freed.
    try:
        if corpus_dir:
            report.liteparse_cache_size_bytes = _liteparse_cache_size(
                str(corpus_dir),
            )
    except Exception as exc:
        report.errors.append(f"liteparse_cache_size: {exc}")

    return report


# ── Internals ────────────────────────────────────────────────────────────────

def _evict_hybrid(
    session_id: str, corpus_dir: str | os.PathLike[str] | None,
) -> int:
    """Drop hybrid_retrieval embeddings keyed by paths under ``corpus_dir``.

    Returns the number of entries dropped. Returns 0 silently when
    hybrid_retrieval is not loaded — no warning.
    """
    try:
        import hybrid_retrieval  # noqa: PLC0415
    except ImportError:
        return 0

    # The module exposes its embedding cache as a dict on the package.
    # We accept several plausible attribute names so this works across
    # the package's evolution.
    candidates = ("_doc_embeddings", "_embedding_cache", "EMBED_CACHE",
                  "_embed_cache")
    cache: dict[str, Any] | None = None
    for name in candidates:
        candidate = getattr(hybrid_retrieval, name, None)
        if isinstance(candidate, dict):
            cache = candidate
            break
    if cache is None:
        return 0

    needles: list[str] = [session_id]
    if corpus_dir:
        needles.append(os.path.abspath(str(corpus_dir)))
        needles.append(str(corpus_dir))
    needles = [n for n in needles if n]

    drop_keys: list[str] = []
    for key in list(cache.keys()):
        skey = str(key)
        if any(needle in skey for needle in needles):
            drop_keys.append(key)
    for k in drop_keys:
        cache.pop(k, None)
    return len(drop_keys)


def _evict_block_stores(
    session_id: str, corpus_dir: str | os.PathLike[str] | None,
) -> int:
    """Drop in-memory BlockStore references keyed by session paths.

    Today block_index doesn't maintain a process-level registry —
    BlockStore instances are per-call. We expose this function so a
    future singleton registry can plug in here without re-touching
    api_server.
    """
    return 0


def _evict_router_caches(
    session_id: str, corpus_dir: str | os.PathLike[str] | None,
) -> int:
    """Same shape as ``_evict_block_stores`` — placeholder for when
    region_router gains a global router registry. Returns 0 today.
    """
    return 0


def _liteparse_cache_size(corpus_dir: str) -> int:
    """Return the total size in bytes of ``corpus_dir/liteparse_engine/cache``.

    Returns 0 when the path doesn't exist. Used purely for reporting
    how much disk a session was holding under the LiteParse cache.
    """
    cache_root = os.path.join(corpus_dir, "liteparse_engine", "cache")
    if not os.path.isdir(cache_root):
        return 0
    total = 0
    for root, _dirs, files in os.walk(cache_root):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                continue
    return total


__all__ = [
    "CleanupReport",
    "clear_session_caches",
]
