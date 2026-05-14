"""Thin wrapper around ``faiss.IndexFlatIP`` for cosine similarity.

We use inner product (IP) instead of L2 because all vectors are normalized
at encode time (``normalize_embeddings=True`` in ``models.py``); for unit
vectors, inner product == cosine similarity. ``IndexFlatIP`` is a brute-
force exact search — fine for the small corpus sizes we deal with (~1k
vectors per doc) and avoids the training step ``IndexIVFFlat`` would need.

Each index keeps a parallel ``payloads: list[dict]`` array. The dict at
position ``i`` belongs to the vector at FAISS row ``i``. Searches return
``(score, payload)`` tuples. We never delete from the index — the cache
evicts the whole ``DocEmbeddings`` object instead.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class HybridIndex:
    """In-memory cosine-similarity index over normalized vectors.

    The ``faiss`` import is deferred to construction time so importing this
    module without the dep doesn't crash. Callers should check
    ``hybrid_retrieval.HYBRID_AVAILABLE`` before instantiating.
    """

    def __init__(self, dim: int) -> None:
        import faiss  # noqa: PLC0415
        self._dim = int(dim)
        self._index = faiss.IndexFlatIP(self._dim)
        self._payloads: list[dict[str, Any]] = []

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def size(self) -> int:
        return self._index.ntotal

    def add(self, vectors: np.ndarray, payloads: list[dict[str, Any]]) -> None:
        if vectors.size == 0:
            return
        if vectors.ndim != 2 or vectors.shape[1] != self._dim:
            raise ValueError(
                f"expected (N, {self._dim}) vectors, got shape {vectors.shape}"
            )
        if len(payloads) != vectors.shape[0]:
            raise ValueError(
                f"payload/vector count mismatch: {len(payloads)} vs {vectors.shape[0]}"
            )
        self._index.add(np.ascontiguousarray(vectors, dtype="float32"))
        self._payloads.extend(payloads)

    def search(
        self,
        query_vec: np.ndarray,
        k: int,
    ) -> list[tuple[float, dict[str, Any]]]:
        """Return up to ``k`` ``(score, payload)`` pairs, highest score first.

        ``query_vec`` may be a single (dim,) vector or a batch (1, dim).
        Returns at most ``min(k, size)`` results.
        """
        if self.size == 0 or k <= 0:
            return []
        q = np.atleast_2d(query_vec).astype("float32", copy=False)
        if q.shape[1] != self._dim:
            raise ValueError(
                f"query dim {q.shape[1]} != index dim {self._dim}"
            )
        k = min(k, self.size)
        scores, idxs = self._index.search(q, k)
        out: list[tuple[float, dict[str, Any]]] = []
        for s, i in zip(scores[0].tolist(), idxs[0].tolist()):
            if i < 0 or i >= len(self._payloads):
                continue
            out.append((float(s), self._payloads[i]))
        return out

    def search_filtered(
        self,
        query_vec: np.ndarray,
        k: int,
        page_set: set[int],
    ) -> list[tuple[float, dict[str, Any]]]:
        """Search and post-filter to payloads whose ``page_number`` is in
        ``page_set``. We over-fetch by 4× to compensate for the filter rate;
        falls back to the full unfiltered top-k if nothing survives.
        """
        if not page_set:
            return self.search(query_vec, k)
        raw = self.search(query_vec, k * 4)
        filtered = [
            (s, p) for s, p in raw
            if int(p.get("page_number", -1)) in page_set
        ]
        return filtered[:k] if filtered else raw[:k]
