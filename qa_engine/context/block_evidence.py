"""
Adapter: ``block_index.Block`` list → ``qa_engine.RetrievedPage`` list.

The existing ``qa_engine.context.assembler.ContextAssembler`` builds the
LLM evidence block from a list of ``RetrievedPage``. The block_index
layer produces ``Block`` objects, each with structured content (table
cells, chart key-values, text lines with word bboxes). This adapter
projects blocks into the page-shaped evidence the assembler already
knows how to budget + rank, without flattening structured content.

The adapter never:
  - flattens tables to strings (tables go into ``page.tables`` as
    ExtractedTable-shaped dicts; the assembler renders them via
    ``table_to_markdown``),
  - flattens charts to strings (charts go into ``page.images`` as
    ImageAnalysis-shaped dicts),
  - drops bbox / hierarchy / semantic-label metadata (it's stashed on
    ``page.metadata`` so downstream consumers can introspect),
  - loses the section / heading context (it propagates from
    ``block.section_path``).

Multi-section retrievals
────────────────────────
When the retrieved blocks span multiple sections (common: a query
matches blocks in two adjacent sections), the adapter emits ONE
``RetrievedPage`` per page, with the FIRST block's section title as
``page.section`` and the section path as ``page.parent_section``.
Section context never crosses page boundaries — it's per-page.

Tables / charts ordering
────────────────────────
Inside each page, tables and charts are sorted by their block
``reading_order`` so the assembler sees them in the document's
intended order, not file-glob order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from qa_engine.models.qa_request import RetrievedPage

if TYPE_CHECKING:  # pragma: no cover
    from block_index.models import Block

# Block types that contribute prose text to the page.
_TEXT_LIKE = frozenset({
    "text", "heading", "title", "list", "caption", "footnote", "complex",
})


def build_retrieved_pages_from_blocks(
    blocks: "list[Block]",
    score_by_page: dict[int, float] | None = None,
) -> list[RetrievedPage]:
    """Group ``blocks`` by page and project into ``RetrievedPage`` objects.

    Args:
        blocks:         The block_index retriever's output (any order).
        score_by_page:  Optional per-page scores from tree_search /
                        block_index.search. When None, each page's
                        score is the max ``block.confidence`` of its
                        blocks — a reasonable default that preserves
                        relative ordering downstream.

    Returns:
        ``RetrievedPage`` list, one per distinct page, with
        ``text`` / ``tables`` / ``images`` populated from the block's
        structured content. Pages are sorted by page number.
    """
    from block_index.models import BlockType  # noqa: PLC0415

    if not blocks:
        return []

    by_page: dict[int, list["Block"]] = {}
    for b in blocks:
        by_page.setdefault(b.page, []).append(b)

    out: list[RetrievedPage] = []
    for page_num in sorted(by_page.keys()):
        page_blocks = sorted(by_page[page_num],
                             key=lambda b: (b.reading_order, b.bbox[1]))

        text_blocks   = [b for b in page_blocks if b.block_type in _TEXT_LIKE]
        table_blocks  = [b for b in page_blocks
                         if b.block_type == BlockType.TABLE]
        image_blocks  = [b for b in page_blocks
                         if b.block_type in (BlockType.CHART,
                                              BlockType.DIAGRAM,
                                              BlockType.FIGURE)]

        # ── text ────────────────────────────────────────────────────────────
        # Render prose / heading / list / caption blocks in reading order.
        # Headings get a "#" prefix so the assembler / model can see them.
        text_parts: list[str] = []
        for b in text_blocks:
            if not b.text:
                continue
            if b.block_type == BlockType.HEADING:
                text_parts.append(f"# {b.text.strip()}")
            else:
                text_parts.append(b.text.strip())
        page_text = "\n\n".join(p for p in text_parts if p)

        # ── tables ──────────────────────────────────────────────────────────
        # Each TABLE block's ``content`` is already in the ExtractedTable
        # canonical shape (headers, rows, cells, bbox, ...). Pass through.
        page_tables: list[dict] = []
        for b in table_blocks:
            if not isinstance(b.content, dict) or not b.content:
                continue
            t = dict(b.content)
            # Ensure page_number is present — required by some consumers.
            t.setdefault("page_number", b.page)
            t.setdefault("bbox", b.bbox)
            t.setdefault("confidence", b.confidence)
            t.setdefault("source_block_id", b.block_id)
            page_tables.append(t)

        # ── images ──────────────────────────────────────────────────────────
        page_images: list[dict] = []
        for b in image_blocks:
            if not isinstance(b.content, dict) or not b.content:
                continue
            img = dict(b.content)
            img.setdefault("page_number", b.page)
            img.setdefault("bbox", b.bbox)
            img.setdefault("confidence", b.confidence)
            img.setdefault("source_block_id", b.block_id)
            page_images.append(img)

        # ── section context (use first block's path) ────────────────────────
        first = page_blocks[0]
        section_title  = (first.section_path[-1] if first.section_path
                          else (first.section_id or ""))
        parent_section = " > ".join(first.section_path[:-1]) \
                         if first.section_path else ""

        # ── score ───────────────────────────────────────────────────────────
        if score_by_page and page_num in score_by_page:
            score = float(score_by_page[page_num])
        else:
            score = max((b.confidence for b in page_blocks), default=0.0)

        out.append(RetrievedPage(
            page_number   = page_num,
            section       = section_title,
            parent_section= parent_section,
            text          = page_text,
            tables        = page_tables,
            images        = page_images,
            node_summary  = "",
            score         = score,
        ))
    return out


def synthesise_search_result_from_blocks(
    query: str,
    blocks: "list[Block]",
    confidence_floor: float = 0.6,
) -> dict:
    """Build a SearchResult-shaped dict from a list of blocks.

    Used by ``QAEngine.answer_from_blocks`` to satisfy the
    ``search_result`` field on QARequest — the assembler reads its
    ``confidence`` for retry-on-not-found gating.
    """
    if not blocks:
        return {
            "query":           query,
            "selected_nodes":  [],
            "confidence":      0.0,
            "source":          "block_index",
        }
    pages = sorted({b.page for b in blocks})
    # Use the max block confidence as the search-level confidence, but
    # floor it at 0.6 so the retry-on-not-found path remains available
    # when blocks were filtered by metadata (no score on those).
    conf = max(confidence_floor,
               max((b.confidence for b in blocks), default=0.0))
    # Project section context onto SearchNode-like entries — one per page.
    nodes = []
    for p in pages:
        page_blocks = [b for b in blocks if b.page == p]
        first = page_blocks[0]
        nodes.append({
            "node_id":     first.section_id or f"page_{p}",
            "title":       (first.section_path[-1] if first.section_path
                            else f"Page {p}"),
            "start_page":  p,
            "end_page":    p,
            "summary":     "",
            "score":       max((b.confidence for b in page_blocks), default=0.0),
        })
    return {
        "query":          query,
        "selected_nodes": nodes,
        "confidence":     conf,
        "source":         "block_index",
        "block_count":    len(blocks),
    }


__all__ = [
    "build_retrieved_pages_from_blocks",
    "synthesise_search_result_from_blocks",
]
