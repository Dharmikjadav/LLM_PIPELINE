"""
Data model for LiteParse-produced page content.

LiteParse emits its own JSON shape. We project it into our internal
``LiteParsePage`` so downstream consumers (region_router providers,
vision_gate) speak one schema regardless of LiteParse version drift.

Three core types:

  - ``LiteParseBlock`` — one block with bbox + text + type.
  - ``LiteParseTable`` — table with header rows + body rows + bbox.
  - ``LiteParsePage``  — per-page bundle: text blocks + tables +
                        figure regions + page-level confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


# ── Block kinds — keep aligned with region_router.models.RegionType ──────────
# We use string constants (not Enum) so JSON round-trips need no encoder.
class LiteParseKind:
    TEXT     = "text"
    HEADING  = "heading"
    TITLE    = "title"
    LIST     = "list"
    TABLE    = "table"
    FIGURE   = "figure"           # generic image / chart / diagram region
    CHART    = "chart"
    CAPTION  = "caption"
    FOOTNOTE = "footnote"
    HEADER   = "header"
    FOOTER   = "footer"
    UNKNOWN  = "unknown"


@dataclass
class LiteParseBlock:
    """One layout block with bbox + text content."""

    kind:        str = LiteParseKind.UNKNOWN
    bbox:        list[float] = field(default_factory=lambda: [0, 0, 0, 0])
    text:        str = ""
    confidence:  float = 0.0
    block_id:    str = ""
    extras:      dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "LiteParseBlock":
        return LiteParseBlock(
            kind       = str(d.get("kind", LiteParseKind.UNKNOWN)),
            bbox       = [float(x) for x in d.get("bbox", [0, 0, 0, 0])],
            text       = str(d.get("text", "")),
            confidence = float(d.get("confidence", 0.0)),
            block_id   = str(d.get("block_id", "")),
            extras     = dict(d.get("extras", {})),
        )


@dataclass
class LiteParseTable:
    """One reconstructed table.

    LiteParse may emit headers/rows separately, or pre-merged as one
    grid. We normalise to ``headers`` + ``rows`` (list of dicts keyed
    by header). ``cells`` is the raw cell list for callers that want
    bbox-level access.
    """

    bbox:        list[float] = field(default_factory=lambda: [0, 0, 0, 0])
    title:       str = ""
    headers:     list[str] = field(default_factory=list)
    rows:        list[list[str]] = field(default_factory=list)
    rows_keyed:  list[dict[str, str]] = field(default_factory=list)
    cells:       list[dict[str, Any]] = field(default_factory=list)
    confidence:  float = 0.0
    table_id:    str = ""
    extras:      dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "LiteParseTable":
        return LiteParseTable(
            bbox       = [float(x) for x in d.get("bbox", [0, 0, 0, 0])],
            title      = str(d.get("title", "")),
            headers    = [str(h) for h in d.get("headers", [])],
            rows       = [[str(c) for c in r] for r in d.get("rows", [])],
            rows_keyed = [dict(r) for r in d.get("rows_keyed", [])],
            cells      = [dict(c) for c in d.get("cells", [])],
            confidence = float(d.get("confidence", 0.0)),
            table_id   = str(d.get("table_id", "")),
            extras     = dict(d.get("extras", {})),
        )


@dataclass
class LiteParsePage:
    """All LiteParse output for a single page."""

    page:        int = 0
    page_size:   list[float] = field(default_factory=lambda: [0, 0])
    blocks:      list[LiteParseBlock] = field(default_factory=list)
    tables:      list[LiteParseTable] = field(default_factory=list)
    figures:     list[LiteParseBlock] = field(default_factory=list)
    avg_confidence: float = 0.0
    elapsed_sec: float = 0.0
    extras:      dict[str, Any] = field(default_factory=dict)

    # ── Convenience views ────────────────────────────────────────────────────

    def text_blocks(self) -> list[LiteParseBlock]:
        return [b for b in self.blocks if b.kind in (
            LiteParseKind.TEXT, LiteParseKind.HEADING, LiteParseKind.TITLE,
            LiteParseKind.LIST, LiteParseKind.CAPTION, LiteParseKind.FOOTNOTE,
        )]

    def has_visual_content(self) -> bool:
        """True iff the page contains a CHART or FIGURE block."""
        return any(b.kind in (LiteParseKind.CHART, LiteParseKind.FIGURE)
                   for b in self.blocks) or bool(self.figures)

    def total_text_chars(self) -> int:
        return sum(len(b.text) for b in self.blocks if b.text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page":           self.page,
            "page_size":      self.page_size,
            "blocks":         [b.to_dict() for b in self.blocks],
            "tables":         [t.to_dict() for t in self.tables],
            "figures":        [f.to_dict() for f in self.figures],
            "avg_confidence": round(self.avg_confidence, 4),
            "elapsed_sec":    round(self.elapsed_sec, 4),
            "extras":         self.extras,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "LiteParsePage":
        return LiteParsePage(
            page           = int(d.get("page", 0)),
            page_size      = [float(x) for x in d.get("page_size", [0, 0])],
            blocks         = [LiteParseBlock.from_dict(b)
                              for b in d.get("blocks", [])],
            tables         = [LiteParseTable.from_dict(t)
                              for t in d.get("tables", [])],
            figures        = [LiteParseBlock.from_dict(f)
                              for f in d.get("figures", [])],
            avg_confidence = float(d.get("avg_confidence", 0.0)),
            elapsed_sec    = float(d.get("elapsed_sec", 0.0)),
            extras         = dict(d.get("extras", {})),
        )


__all__ = [
    "LiteParseKind",
    "LiteParseBlock",
    "LiteParseTable",
    "LiteParsePage",
]
