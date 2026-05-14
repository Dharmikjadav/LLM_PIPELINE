"""
Block-level retrieval API.

Every retrieval method returns ``list[BlockHit]``: a ``Block`` plus an
opaque score and a list of match-reason strings. Callers can sort,
truncate, or rerank as they wish.

Supported retrieval modes (composable via ``filter()``):

  - metadata filtering          types, pages, sections, semantic_labels,
                                min_confidence
  - section matching            section_id ∈ {...}
  - heading matching            heading text contains / equals query
  - coordinate-aware retrieval  bbox + IoU threshold
  - semantic region retrieval   one or more semantic_labels match
  - structured block retrieval  block_type ∈ {table, chart, ...}
  - layout-aware retrieval      column index, reading_order range
  - table-aware retrieval       only TABLE blocks; optional cell-key search

The text-based ``search`` method runs a tiny TF-style keyword score
across the lower-cased block text. No embeddings here — for hybrid
semantic search use the ``hybrid_retrieval`` package and pass its
results into ``rerank``. The retriever is deliberately small +
deterministic; embeddings are an optional bolt-on, not a core
dependency.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from block_index import config
from block_index.models import Block, BlockType
from block_index.store import BlockStore


# ── BlockHit ─────────────────────────────────────────────────────────────────

@dataclass
class BlockHit:
    block:    Block
    score:    float
    reasons:  list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "block":   self.block.to_dict(),
            "score":   round(self.score, 4),
            "reasons": list(self.reasons),
        }


# ── Retriever ────────────────────────────────────────────────────────────────

class BlockRetriever:
    """Coordinate-, metadata-, and section-aware block retrieval."""

    def __init__(self, store: BlockStore) -> None:
        self.store = store

    # ── Filter pipeline ──────────────────────────────────────────────────────

    def filter(
        self,
        types:           list[str] | None = None,
        pages:           list[int] | None = None,
        page_range:      tuple[int, int] | None = None,
        section_ids:     list[str] | None = None,
        semantic_labels: list[str] | None = None,
        bbox:            list[float] | None = None,
        min_iou:         float = config.SPATIAL_FILTER_MIN_IOU,
        column:          int | None = None,
        reading_order_range: tuple[int, int] | None = None,
        min_confidence:  float = 0.0,
        exclude_headers_footers: bool = False,
    ) -> list[Block]:
        """Apply every supplied filter, AND-style. Empty filters mean
        "no constraint". Returns blocks sorted by (page, reading_order).
        """
        # Build the smallest candidate set we can up-front.
        if types:
            candidates = self.store.by_types(types)
        elif section_ids:
            candidates: list[Block] = []
            for sid in section_ids:
                candidates.extend(self.store.by_section(sid))
        elif pages:
            candidates = self.store.by_pages(pages)
        else:
            candidates = self.store.blocks()

        keep: list[Block] = []
        wanted_labels = {lbl.lower() for lbl in (semantic_labels or [])}
        for b in candidates:
            if pages and b.page not in pages:
                continue
            if page_range and not (
                page_range[0] <= b.page <= page_range[1]
            ):
                continue
            if section_ids and b.section_id not in section_ids:
                continue
            if types and b.block_type not in types:
                continue
            if wanted_labels and not (wanted_labels &
                                       set(b.semantic_labels)):
                continue
            if bbox and _iou(b.bbox, bbox) < min_iou:
                continue
            if column is not None and b.column != column:
                continue
            if reading_order_range and not (
                reading_order_range[0] <= b.reading_order
                <= reading_order_range[1]
            ):
                continue
            if b.confidence < min_confidence:
                continue
            if exclude_headers_footers and b.block_type in (
                BlockType.HEADER, BlockType.FOOTER,
            ):
                continue
            keep.append(b)

        keep.sort(key=lambda x: (x.page, x.reading_order))
        return keep

    # ── Keyword search ───────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = config.DEFAULT_TOP_K,
        types: list[str] | None = None,
        sections: list[str] | None = None,
        pages:  list[int] | None = None,
        semantic_labels: list[str] | None = None,
        min_confidence: float = 0.0,
    ) -> list[BlockHit]:
        """Keyword search restricted by the supplied metadata filters.

        Scoring: term-frequency weighted by inverse block-length. We do
        NOT do TF-IDF across the corpus — the corpus is one document,
        so document-frequency is meaningless. The score is normalised
        to [0, 1] before returning.
        """
        terms = _tokenise_query(query)
        if not terms:
            return []
        candidates = self.filter(
            types=types, section_ids=sections, pages=pages,
            semantic_labels=semantic_labels,
            min_confidence=min_confidence,
        )
        hits: list[BlockHit] = []
        for b in candidates:
            text = self.store.lower_text(b.block_id)
            if not text:
                continue
            score, reasons = _keyword_score(text, terms)
            if score > 0:
                # Modest bonus for HEADING / TABLE / CHART blocks — they're
                # high-signal even at lower term-frequency.
                if b.block_type == BlockType.HEADING:
                    score *= 1.5
                    reasons.append("heading_boost")
                elif b.block_type == BlockType.TABLE:
                    score *= 1.3
                    reasons.append("table_boost")
                hits.append(BlockHit(block=b, score=score, reasons=reasons))

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[: max(0, top_k)]

    # ── Section + heading conveniences ───────────────────────────────────────

    def find_section_by_heading(
        self, heading_query: str,
    ) -> list[Block]:
        """Return every block whose heading_text matches the query.

        Caller can take the first match's ``section_id`` and call
        ``blocks_in_section()`` to pull every block under that heading.
        """
        return self.store.headings_containing(heading_query)

    def blocks_in_section(
        self, section_id: str,
        types: list[str] | None = None,
    ) -> list[Block]:
        out = self.store.by_section(section_id)
        if types:
            out = [b for b in out if b.block_type in types]
        out.sort(key=lambda b: (b.page, b.reading_order))
        return out

    # ── Coordinate-aware retrieval ───────────────────────────────────────────

    def blocks_in_bbox(
        self, page: int, bbox: list[float],
        min_iou: float = config.SPATIAL_FILTER_MIN_IOU,
    ) -> list[Block]:
        """Blocks on ``page`` whose bbox overlaps ``bbox`` by ≥ ``min_iou``."""
        out: list[Block] = []
        for b in self.store.by_page(page):
            if _iou(b.bbox, bbox) >= min_iou:
                out.append(b)
        out.sort(key=lambda b: b.reading_order)
        return out

    def blocks_in_column(self, page: int, column: int) -> list[Block]:
        return [b for b in self.store.by_page(page) if b.column == column]

    # ── Table-aware ──────────────────────────────────────────────────────────

    def tables_containing(self, query: str) -> list[BlockHit]:
        """Return TABLE blocks whose flat text view contains the query.

        Cells are concatenated by ``Block.derive_text`` so a query like
        "asia revenue" matches a table that has those words anywhere
        in headers + cells.
        """
        return self.search(query, types=[BlockType.TABLE])

    def all_tables(
        self, sections: list[str] | None = None,
    ) -> list[Block]:
        if sections:
            blocks: list[Block] = []
            for sid in sections:
                blocks.extend(
                    b for b in self.store.by_section(sid)
                    if b.block_type == BlockType.TABLE
                )
            return blocks
        return self.store.by_type(BlockType.TABLE)


# ── Geometry + scoring helpers ───────────────────────────────────────────────

def _iou(a: list[float], b: list[float]) -> float:
    if len(a) != 4 or len(b) != 4:
        return 0.0
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    a_area = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    b_area = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union  = a_area + b_area - inter
    return inter / union if union > 0 else 0.0


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenise_query(query: str) -> list[str]:
    if not query:
        return []
    return [
        t.lower() for t in _TOKEN_RE.findall(query)
        if t.lower() not in config.QUERY_STOPWORDS and len(t) > 1
    ]


def _keyword_score(
    text_lower: str, terms: list[str],
) -> tuple[float, list[str]]:
    """Term-frequency over the block, normalised by sqrt(length).

    Returns (score, matched_terms). Score is bounded in [0, 1] for
    reasonable block sizes.
    """
    if not text_lower or not terms:
        return 0.0, []
    matched: list[str] = []
    tf = 0
    for t in terms:
        c = text_lower.count(t)
        if c > 0:
            tf += c
            matched.append(t)
    if tf == 0:
        return 0.0, []
    # sqrt-length normalisation keeps short blocks competitive without
    # pathological inflation when a single word matches in a one-word block.
    import math
    norm = math.sqrt(max(len(text_lower), 8))
    score = min(1.0, tf / norm * 0.5)
    return score, matched


__all__ = ["BlockHit", "BlockRetriever"]
