"""HybridReranker — semantic re-ordering of tree-search candidates.

Contract
────────
Input:  a SearchResult dict from ``tree_search.TreeSearcher``
Output: same dict, with ``selected_nodes`` reordered (in place) by a blend
        of the original PageIndex score and a semantic similarity score
        derived from BGE-M3 (text) and CLIP (charts).

PageIndex stays primary: ``SEMANTIC_WEIGHT`` defaults to 0.40, so a node
the tree search ranked highly will only be displaced if its semantic
similarity to the query is materially worse than a sibling. Nodes the
tree search rejected outright never enter the candidate pool — this is a
re-ranker, not a parallel retriever.
"""

from __future__ import annotations

import time
from typing import Any

from hybrid_retrieval import config
from hybrid_retrieval.deps import HYBRID_AVAILABLE, MISSING_DEPS


_CHART_KEYWORDS_CACHE: frozenset[str] | None = None


def _chart_keywords() -> frozenset[str]:
    """Lazy-load CHART_KEYWORDS from lib.finance_aliases."""
    global _CHART_KEYWORDS_CACHE
    if _CHART_KEYWORDS_CACHE is None:
        try:
            from lib.finance_aliases import CHART_KEYWORDS  # noqa: PLC0415
            _CHART_KEYWORDS_CACHE = frozenset(CHART_KEYWORDS)
        except Exception:
            _CHART_KEYWORDS_CACHE = frozenset()
    return _CHART_KEYWORDS_CACHE


def _wants_image_search(query: str, intent: dict[str, Any] | None) -> bool:
    """True when the query carries chart/image cues OR routing said so."""
    if intent and intent.get("intent") in ("visual", "chart_lookup"):
        return True
    q = (query or "").lower()
    if not q:
        return False
    kws = _chart_keywords()
    return any(kw in q for kw in kws if kw)


class HybridReranker:
    """Stateless wrapper around the per-query re-rank pipeline."""

    def __init__(
        self,
        semantic_weight: float = config.SEMANTIC_WEIGHT,
        image_weight: float = config.IMAGE_QUERY_WEIGHT,
        rerank_top_k: int = config.RERANK_TOP_K,
    ) -> None:
        if not HYBRID_AVAILABLE:
            raise RuntimeError(
                f"HybridReranker requires {MISSING_DEPS}. "
                f"Install: pip install -r hybrid_retrieval/requirements.txt"
            )
        self.semantic_weight = max(0.0, min(1.0, float(semantic_weight)))
        self.image_weight = max(0.0, min(1.0, float(image_weight)))
        self.rerank_top_k = int(rerank_top_k)
        # Spawning the eviction daemon here means it only starts when the
        # user actually opts into hybrid retrieval — import-only paths don't
        # leave a stray thread behind.
        from hybrid_retrieval.cleanup import start_eviction  # noqa: PLC0415
        start_eviction()

    def rerank(
        self,
        search_result: dict[str, Any],
        intent: dict[str, Any] | None,
        doc_id: str,
        pages_dir: str,
        tables_dir: str,
        images_dir: str,
        pdf_path: str | None = None,
        verbose: bool = False,
    ) -> dict[str, Any]:
        from hybrid_retrieval.doc_cache import get_doc_cache  # noqa: PLC0415
        from hybrid_retrieval.models import TextEmbedder, ImageEmbedder  # noqa: PLC0415

        nodes = search_result.get("selected_nodes") or []
        query = str(search_result.get("query", "")).strip()
        if not nodes or not query:
            return search_result

        cache = get_doc_cache()
        doc = cache.get_or_build(
            doc_id=doc_id,
            pages_dir=pages_dir,
            tables_dir=tables_dir,
            images_dir=images_dir,
            pdf_path=pdf_path,
            verbose=verbose,
        )

        if doc.text_index.size == 0:
            # Nothing was embedded (e.g., empty doc). Pass-through.
            return search_result

        t0 = time.perf_counter()
        text_enc = TextEmbedder.get()
        q_text = text_enc.encode([query])[0]

        wants_image = _wants_image_search(query, intent) and \
                      doc.image_index is not None and \
                      doc.image_index.size > 0
        q_image = None
        if wants_image:
            try:
                img_enc = ImageEmbedder.get()
                q_image = img_enc.encode_text([query])[0]
            except Exception:
                wants_image = False

        # Score every selected node against the query.
        annotated: list[tuple[float, dict[str, Any]]] = []
        for node in nodes:
            sem_score, img_score = self._score_node(
                node, q_text, q_image, doc, wants_image,
            )
            base = float(node.get("score", 0.0))
            blended = (1.0 - self.semantic_weight) * base \
                      + self.semantic_weight * sem_score
            if wants_image and img_score > 0:
                # Image score blends in proportionally to image_weight on top
                # of the already-blended text score. Capped so it can boost
                # but not dominate — chart-heavy questions still respect
                # PageIndex hierarchy.
                blended = (1.0 - self.image_weight) * blended \
                          + self.image_weight * img_score
            node["_pageindex_score"] = base
            node["_semantic_score"]  = round(sem_score, 4)
            node["_image_score"]     = round(img_score, 4)
            node["_blended_score"]   = round(blended, 4)
            node["score"] = blended
            annotated.append((blended, node))

        annotated.sort(key=lambda kv: kv[0], reverse=True)
        capped = [n for _, n in annotated[: max(1, self.rerank_top_k)]]
        search_result["selected_nodes"] = capped
        search_result.setdefault("search_stats", {})["hybrid_rerank_ms"] = int(
            (time.perf_counter() - t0) * 1000
        )
        search_result["search_stats"]["hybrid_image_used"] = bool(wants_image)
        return search_result

    # ── Internals ───────────────────────────────────────────────────────────

    def _score_node(
        self,
        node: dict[str, Any],
        q_text,
        q_image,
        doc,
        wants_image: bool,
    ) -> tuple[float, float]:
        """Return ``(text_score, image_score)`` for one node.

        Score = mean of the top-3 page-level similarities inside the node,
        clamped to [0, 1]. Cosine similarity is already in [-1, 1] but
        normalized BGE-M3 embeddings rarely go below 0 in practice.
        """
        start = int(node.get("start_page", 0))
        end   = int(node.get("end_page", start))
        if end < start:
            end = start
        pages = set(range(start, end + 1))

        # Text side.
        text_hits = doc.text_index.search_filtered(q_text, k=12, page_set=pages)
        per_page: dict[int, float] = {}
        for s, payload in text_hits:
            pn = int(payload.get("page_number", -1))
            if pn in pages:
                if s > per_page.get(pn, -1e9):
                    per_page[pn] = s
        top = sorted(per_page.values(), reverse=True)[:3]
        text_score = max(0.0, sum(top) / max(1, len(top))) if top else 0.0

        # Image side.
        image_score = 0.0
        if wants_image and q_image is not None and doc.image_index is not None:
            img_hits = doc.image_index.search_filtered(
                q_image, k=8, page_set=pages,
            )
            img_per_page: dict[int, float] = {}
            for s, payload in img_hits:
                pn = int(payload.get("page_number", -1))
                if pn in pages and s > img_per_page.get(pn, -1e9):
                    img_per_page[pn] = s
            if img_per_page:
                image_score = max(0.0, max(img_per_page.values()))

        return text_score, image_score
