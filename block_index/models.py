"""
Data model for block_index.

The hard rule: NO FLATTENING. Every block stores its STRUCTURED content
(tables as cells, charts as key-values, text as lines with word
bboxes). The convenience ``text`` field is a layout-aware string view
— derived from the structured content, never replacing it.

Two top-level types:

  - ``Block``   one structurally-identified unit of content on a page
                (text paragraph, table, chart, heading, caption,
                figure, list item, etc.) with full metadata.

  - ``Chunk``   a retrieval-time grouping of blocks for evidence
                assembly. Chunks respect block boundaries, section
                boundaries, and table integrity (a table is one chunk
                minimum). Chunks are NOT character-sliced.

Round-trip JSON for both is exact: ``Block.to_dict() →
Block.from_dict()`` and ``Chunk.to_dict() → Chunk.from_dict()``
preserve every field including nested structured content.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


# ── Block type enum (strings, JSON-friendly) ─────────────────────────────────

class BlockType:
    """Canonical block-type vocabulary.

    Kept as a plain class with string constants (rather than an Enum)
    so JSON round-trips don't need a custom encoder and downstream
    consumers don't need to import the class.
    """
    TEXT          = "text"
    HEADING       = "heading"          # any heading regardless of level
    TITLE         = "title"            # document title, page banner
    LIST          = "list"
    TABLE         = "table"            # bordered / borderless — distinguished in metadata
    CHART         = "chart"
    DIAGRAM       = "diagram"
    FIGURE        = "figure"
    FORMULA       = "formula"
    CAPTION       = "caption"
    FOOTNOTE      = "footnote"
    HEADER        = "header"           # page running header
    FOOTER        = "footer"           # page running footer
    COMPLEX       = "complex"          # MinerU-class fallback content
    UNKNOWN       = "unknown"

    @classmethod
    def all(cls) -> list[str]:
        return [v for k, v in vars(cls).items()
                if k.isupper() and isinstance(v, str)]


@dataclass
class Block:
    """One structurally-identified content block."""

    # ── Identity ─────────────────────────────────────────────────────────────
    block_id:        str                       # "doc__page042__r03__b00"
    doc_id:          str | None = None
    page:            int = 0
    block_type:      str = BlockType.UNKNOWN

    # ── Spatial ──────────────────────────────────────────────────────────────
    bbox:            list[float] = field(default_factory=lambda: [0, 0, 0, 0])
    page_size:       list[float] = field(default_factory=lambda: [0, 0])
    column:          int = 0
    reading_order:   int = -1                  # within page

    # ── Content (structured — NEVER flattened to plain text) ─────────────────
    # ``content`` carries the canonical structured payload. Shape depends
    # on block_type:
    #   TEXT/HEADING/...: {"lines": [{"bbox", "text", "words":[{...}]}], "char_count": int}
    #   TABLE:            {"headers": [...], "rows": [...], "cells": [{...}], "n_rows", "n_cols"}
    #   CHART/DIAGRAM:    {"summary": str, "key_values": [...], "categories": [...], "insights": [...]}
    #   FIGURE/FORMULA:   {"caption": str, "raw_text": str}
    #   COMPLEX:          {"markdown": str, "blocks": [...]}
    content:         dict[str, Any] = field(default_factory=dict)

    # The ``text`` field is a convenience VIEW of ``content`` for retrieval
    # / scoring / display. It is derived (see ``Block.derive_text``); the
    # structured content remains the source of truth.
    text:            str = ""

    # ── Hierarchy + section context ──────────────────────────────────────────
    hierarchy_level: int = 0                   # 0 = document root, 1 = chapter, 2 = section, ...
    section_id:      str | None = None         # tree_index node_id this block belongs to
    section_path:    list[str] = field(default_factory=list)
                                                # ancestor titles outermost first
    heading_text:    str | None = None         # if block_type == HEADING, the heading string

    # ── Quality / provenance ─────────────────────────────────────────────────
    confidence:      float = 0.0
    detector:        str | None = None         # which layout detector emitted the region
    provider:        str | None = None         # which extractor filled the content

    # ── Tags ─────────────────────────────────────────────────────────────────
    semantic_labels: list[str] = field(default_factory=list)
                                                # ["kpi", "financial", "revenue", "asia", ...]

    # ── Per-modality metadata ────────────────────────────────────────────────
    ocr_metadata:    dict[str, Any] = field(default_factory=dict)
                                                # {engine, dpi, avg_conf, word_count, ...}
    layout_metadata: dict[str, Any] = field(default_factory=dict)
                                                # {column_count, has_grid, line_count, ...}
    extras:          dict[str, Any] = field(default_factory=dict)
                                                # free-form per-block diagnostics

    # ── Serialization ────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Block":
        return Block(
            block_id        = str(d["block_id"]),
            doc_id          = d.get("doc_id"),
            page            = int(d.get("page", 0)),
            block_type      = str(d.get("block_type", BlockType.UNKNOWN)),
            bbox            = [float(x) for x in d.get("bbox", [0, 0, 0, 0])],
            page_size       = [float(x) for x in d.get("page_size", [0, 0])],
            column          = int(d.get("column", 0)),
            reading_order   = int(d.get("reading_order", -1)),
            content         = dict(d.get("content", {})),
            text            = str(d.get("text", "")),
            hierarchy_level = int(d.get("hierarchy_level", 0)),
            section_id      = d.get("section_id"),
            section_path    = list(d.get("section_path", [])),
            heading_text    = d.get("heading_text"),
            confidence      = float(d.get("confidence", 0.0)),
            detector        = d.get("detector"),
            provider        = d.get("provider"),
            semantic_labels = list(d.get("semantic_labels", [])),
            ocr_metadata    = dict(d.get("ocr_metadata", {})),
            layout_metadata = dict(d.get("layout_metadata", {})),
            extras          = dict(d.get("extras", {})),
        )

    # ── Text view (derived, never overwrites structured content) ─────────────

    def derive_text(self) -> str:
        """Build the layout-aware ``text`` view from ``content``.

        Called by the builder after content is filled. The result is a
        deterministic, layout-aware string suitable for keyword search
        + embedding — but the structured content stays in ``content``.
        """
        c = self.content or {}
        bt = self.block_type
        if bt == BlockType.TABLE:
            # Render headers then rows, pipe-separated. Multi-line cells
            # already merged into single strings by the borderless engine.
            rows = c.get("rows") or []
            headers = c.get("headers") or []
            lines: list[str] = []
            if headers:
                lines.append(" | ".join(str(h) for h in headers))
            for r in rows:
                lines.append(" | ".join(str(cell) for cell in r))
            return "\n".join(lines)
        if bt in (BlockType.CHART, BlockType.DIAGRAM):
            parts: list[str] = []
            summary = (c.get("summary") or "").strip()
            if summary:
                parts.append(summary)
            for kv in (c.get("key_values") or []):
                parts.append(f"{kv.get('label', '')}: {kv.get('value', '')}")
            for insight in (c.get("insights") or []):
                parts.append(str(insight))
            return "\n".join(p for p in parts if p)
        if bt == BlockType.COMPLEX:
            return (c.get("markdown") or c.get("text") or "").strip()
        # Default — TEXT / HEADING / LIST / TITLE / CAPTION / FOOTNOTE / etc.
        if "lines" in c:
            return "\n".join((ln.get("text") or "")
                             for ln in c["lines"]).strip()
        return (c.get("text") or c.get("caption") or "").strip()


# ── Chunk model (for retrieval-time evidence packing) ────────────────────────

@dataclass
class Chunk:
    """A retrieval-grouped sequence of blocks.

    Chunks NEVER split a block. They MAY span multiple blocks within
    the same section. A table is always its own chunk (or part of a
    larger chunk that includes the table's surrounding paragraphs —
    but the table itself is never sliced). Headings open new chunks
    when the chunker is configured to ``break_at_headings=True``.
    """

    chunk_id:        str
    doc_id:          str | None = None
    block_ids:       list[str] = field(default_factory=list)
    section_id:      str | None = None
    section_path:    list[str] = field(default_factory=list)
    page_range:      tuple[int, int] = (0, 0)
    text:            str = ""
    token_count:     int = 0
    chunk_type:      str = "mixed"             # "section" | "heading" | "table" | "mixed"
    metadata:        dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["page_range"] = list(self.page_range)
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Chunk":
        pr = d.get("page_range", [0, 0])
        return Chunk(
            chunk_id     = str(d["chunk_id"]),
            doc_id       = d.get("doc_id"),
            block_ids    = list(d.get("block_ids", [])),
            section_id   = d.get("section_id"),
            section_path = list(d.get("section_path", [])),
            page_range   = (int(pr[0]), int(pr[1])),
            text         = str(d.get("text", "")),
            token_count  = int(d.get("token_count", 0)),
            chunk_type   = str(d.get("chunk_type", "mixed")),
            metadata     = dict(d.get("metadata", {})),
        )


__all__ = ["Block", "BlockType", "Chunk"]
