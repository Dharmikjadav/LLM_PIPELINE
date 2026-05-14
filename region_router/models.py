"""
Data model for the region-routing layer.

Every page is parsed into a ``PageRegions`` object containing a list of
``Region`` objects. Each region carries:

  - region_type:  TEXT | TABLE_BORDERED | TABLE_BORDERLESS |
                  CHART | DIAGRAM | FIGURE | FORM |
                  HEADER | FOOTER | COMPLEX
  - bbox:         [x0, y0, x1, y1] in PDF points (top-left origin)
  - reading_order, column: integers preserved across the page so
                           downstream consumers can rebuild prose flow
                           without re-clustering
  - content:      structured payload filled by the matching ``RegionProvider``.
                  For TEXT regions this is a list of {bbox, text, words[]};
                  for TABLE_* it is the existing ExtractedTable.to_dict();
                  for CHART it is the ImageAnalysis.to_dict(); etc.

The model is deliberately serialisable to plain JSON so the downstream
PageIndex / QA / merge stages can read it without a Python import on
``region_router``. This keeps the new layer optional — existing
consumers can still skip the region JSON entirely.

NO FLATTENING. The constraint from the architecture spec is preserved
by always populating ``content`` with structured sub-objects (cells,
lines, words) rather than concatenated strings. The convenience
``text()`` method returns a layout-aware string but never replaces
the structured content.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class RegionType(str, Enum):
    """Enumerated region types — string-valued for JSON round-trip."""

    TEXT             = "text"
    TABLE_BORDERED   = "table_bordered"
    TABLE_BORDERLESS = "table_borderless"
    CHART            = "chart"
    DIAGRAM          = "diagram"
    FIGURE           = "figure"          # decorative / non-chart image
    FORM             = "form"
    HEADER           = "header"
    FOOTER           = "footer"
    COMPLEX          = "complex"         # fallback routed to MinerU


# Mapping from the existing pdf_parser PageClassification.type values to the
# region types they imply at page-level (when no finer layout detector ran).
# Used by the heuristic detector for whole-page fallbacks.
PAGE_TYPE_TO_REGION: dict[str, RegionType] = {
    "text":    RegionType.TEXT,
    "scanned": RegionType.TEXT,         # whole page is text after OCR
    "table":   RegionType.TABLE_BORDERED,
    "chart":   RegionType.CHART,
    "mixed":   RegionType.COMPLEX,      # rare — let downstream decide
}


@dataclass
class Region:
    """One detected region on a page."""

    region_id: str                       # "p010_r02"
    page_number: int                     # 1-based
    region_type: RegionType
    bbox: list[float]                    # [x0, y0, x1, y1] in PDF points
    confidence: float = 0.0
    detector: str = "heuristic"

    # Reading order — assigned by ``router.assign_reading_order``.
    reading_order: int = -1
    column: int = 0

    # Provider results — filled by extraction pass.
    provider: str | None = None
    extraction_status: str = "pending"   # pending | extracted | failed | skipped
    content: dict[str, Any] = field(default_factory=dict)

    # Free-form provider-specific extras (e.g. TATR row/col coords, MinerU
    # raw blocks, vision model name). Keeps ``content`` clean for the
    # canonical structured payload.
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Enum value, not the Enum repr, for JSON round-trip.
        d["region_type"] = self.region_type.value
        return d

    @staticmethod
    def from_dict(d: dict) -> "Region":
        return Region(
            region_id        = str(d["region_id"]),
            page_number      = int(d["page_number"]),
            region_type      = RegionType(d["region_type"]),
            bbox             = [float(x) for x in d.get("bbox", [0, 0, 0, 0])],
            confidence       = float(d.get("confidence", 0.0)),
            detector         = str(d.get("detector", "heuristic")),
            reading_order    = int(d.get("reading_order", -1)),
            column           = int(d.get("column", 0)),
            provider         = d.get("provider"),
            extraction_status= str(d.get("extraction_status", "pending")),
            content          = dict(d.get("content", {})),
            extras           = dict(d.get("extras", {})),
        )

    # ── Layout-aware text view (no flattening) ─────────────────────────────────
    def text(self) -> str:
        """Best-effort plain-text view of the region for prompting.

        Critically, this is a VIEW. The structured ``content`` field is
        the source of truth and is never overwritten by this method.
        Different region types build the view differently:

          - TEXT:               join ``content.lines[i].text`` in order
          - TABLE_*:            pipe-separated rows from ``content.rows``
          - CHART/DIAGRAM:      content.summary  (+ key_values if present)
          - FIGURE/FORM:        ``content.caption`` or empty
          - COMPLEX:            content.text  (MinerU best-effort)
        """
        c = self.content or {}
        if self.region_type == RegionType.TEXT:
            lines = c.get("lines") or []
            return "\n".join((ln.get("text") or "") for ln in lines).strip()
        if self.region_type in (RegionType.TABLE_BORDERED,
                                 RegionType.TABLE_BORDERLESS):
            rows = c.get("rows") or []
            return "\n".join(" | ".join(str(cell) for cell in row) for row in rows)
        if self.region_type in (RegionType.CHART, RegionType.DIAGRAM):
            parts: list[str] = []
            summary = (c.get("summary") or "").strip()
            if summary:
                parts.append(summary)
            kvs = c.get("key_values") or []
            for kv in kvs:
                parts.append(f"{kv.get('label', '')}: {kv.get('value', '')}")
            return "\n".join(parts).strip()
        if self.region_type == RegionType.COMPLEX:
            return (c.get("text") or "").strip()
        return (c.get("caption") or c.get("text") or "").strip()


@dataclass
class PageRegions:
    """All regions detected on one page, plus page-level metadata."""

    page_number: int
    page_size: list[float]               # [width, height] in PDF points
    layout_detector: str = "heuristic"
    column_count: int = 1
    regions: list[Region] = field(default_factory=list)

    # Pipeline-level diagnostics.
    elapsed_sec: float = 0.0
    fallback_used: bool = False          # True iff at least one COMPLEX region

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number":     self.page_number,
            "page_size":       self.page_size,
            "layout_detector": self.layout_detector,
            "column_count":    self.column_count,
            "elapsed_sec":     round(self.elapsed_sec, 4),
            "fallback_used":   self.fallback_used,
            "regions":         [r.to_dict() for r in self.regions],
        }

    @staticmethod
    def from_dict(d: dict) -> "PageRegions":
        return PageRegions(
            page_number     = int(d["page_number"]),
            page_size       = [float(x) for x in d.get("page_size", [0, 0])],
            layout_detector = str(d.get("layout_detector", "heuristic")),
            column_count    = int(d.get("column_count", 1)),
            regions         = [Region.from_dict(r) for r in d.get("regions", [])],
            elapsed_sec     = float(d.get("elapsed_sec", 0.0)),
            fallback_used   = bool(d.get("fallback_used", False)),
        )

    def regions_of(self, *types: RegionType) -> list[Region]:
        """Filter regions by type — convenience for downstream consumers."""
        wanted = set(types)
        return [r for r in self.regions if r.region_type in wanted]
