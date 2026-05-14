"""Hybrid retrieval — semantic re-ranker on top of PageIndex tree search.

Public API
──────────
- ``HybridReranker`` — re-rank a tree-search ``SearchResult`` by blending its
  per-node score with semantic similarity from BGE-M3 (text) and CLIP (chart
  images). PageIndex remains the primary retriever; this layer is a tie-
  breaker / re-ordering pass over the candidate pages it produced.
- ``get_doc_cache`` — process-wide cache of ``DocEmbeddings`` keyed by
  doc_id with idle eviction. Embeddings are temporary: not persisted to
  disk, evicted on idle, dropped on process exit.
- ``HYBRID_AVAILABLE`` — bool. False when torch / sentence-transformers /
  faiss aren't installed; callers should fall back to PageIndex-only.

Install
───────
    pip install -r hybrid_retrieval/requirements.txt

The module degrades gracefully when the heavy dependencies are missing:
``HybridReranker.__init__`` raises a clear error, and the ``query.py``
``--hybrid`` flag prints a one-line install hint before falling back.
"""

from __future__ import annotations

from hybrid_retrieval.deps import HYBRID_AVAILABLE, MISSING_DEPS

__all__ = [
    "HYBRID_AVAILABLE",
    "MISSING_DEPS",
    "HybridReranker",
    "get_doc_cache",
]


def __getattr__(name: str):
    """Lazy import: only pull torch/faiss when the user actually constructs
    a ``HybridReranker``. Avoids paying the ~5 s torch import on every
    query.py invocation when the user doesn't pass --hybrid.
    """
    if name == "HybridReranker":
        from hybrid_retrieval.reranker import HybridReranker as _R
        return _R
    if name == "get_doc_cache":
        from hybrid_retrieval.doc_cache import get_doc_cache as _g
        return _g
    raise AttributeError(name)
