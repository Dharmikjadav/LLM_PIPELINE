"""
Data model for the borderless-table engine.

Canonical output shape (matches the architecture spec verbatim)::

    {
        "type":       "table",
        "headers":    [str, ...],          # column header strings
        "rows":       [[str, ...], ...],   # logical rows (multi-line cells already merged)
        "bbox":       [x0, y0, x1, y1],    # PDF points, top-left origin
        "confidence": 0.0..1.0,
        "page":       int                  # 1-based page number
    }

Additional fields are kept in ``BorderlessTable`` for diagnostics
(column_edges, row_anchors, per-cell bboxes, source) but are NOT
emitted by ``to_canonical()`` so the canonical shape is exactly what
the spec asked for. Use ``to_dict()`` to get the full record.

Why two views?
──────────────
``to_canonical()`` is the contract for downstream consumers that
agreed to the spec shape. ``to_dict()`` is the full record for
debugging, evaluation, and the region_router's structured-JSON
output. Both serialize cleanly; the canonical version is a strict
subset.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Cell:
    """One logical cell with merged multi-line text + its bbox."""
    row: int                              # logical row index (post-merge)
    col: int                              # column index
    bbox: list[float]                     # smallest enclosing bbox over the cell's words
    text: str                             # words joined with single spaces, multi-line cells flattened to one line
    is_header: bool = False
    confidence: float = 0.0               # OCR confidence (1.0 for native text)
    word_count: int = 0
    line_count: int = 1                   # how many visual lines the cell spanned


@dataclass
class BorderlessTable:
    """A reconstructed borderless table."""

    page: int                             # 1-based page number
    bbox: list[float]                     # whole-table bbox in PDF points
    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    confidence: float = 0.0               # overall extraction confidence
    # Reconstruction provenance — useful for debugging without polluting
    # the canonical output shape.
    source: str = "native"                # "native" | "ocr" | "table_transformer" | "pp_structure"
    column_edges: list[float] = field(default_factory=list)
    row_anchors:  list[float] = field(default_factory=list)
    cells:        list[Cell]  = field(default_factory=list)
    n_visual_rows: int = 0                # before multi-line merge
    n_logical_rows: int = 0               # after multi-line merge
    multi_line_cells: int = 0

    # ── Canonical (spec) view ────────────────────────────────────────────────

    def to_canonical(self) -> dict[str, Any]:
        """Return the exact JSON shape from the architecture spec."""
        return {
            "type":       "table",
            "headers":    list(self.headers),
            "rows":       [list(r) for r in self.rows],
            "bbox":       [float(x) for x in self.bbox],
            "confidence": round(float(self.confidence), 4),
            "page":       int(self.page),
        }

    # ── Full diagnostic view ──────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Full record with diagnostics. Used by the engine's JSON output."""
        d = asdict(self)
        d["type"] = "table"
        d["bbox"] = [float(x) for x in self.bbox]
        d["confidence"] = round(float(self.confidence), 4)
        # Cell is a dataclass — asdict already nested correctly.
        return d


__all__ = ["BorderlessTable", "Cell"]
