"""
ExtractedTable dataclass — canonical output of the Table Intelligence Engine.

Every table extracted from a PDF page is represented as one instance of this
class regardless of which extractor produced it (camelot, pdfplumber, OCR).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExtractedTable:
    table_id: str                        # "tbl_010_00" (page_idx)
    page_number: int                     # 1-based
    title: str                           # text block directly above table
    headers: list[str]                   # cleaned column names
    rows: list[list[str]]                # cleaned data rows
    units: str                           # "USD Million", "%" etc.
    bbox: list[float]                    # [x0, y0, x1, y1] in PDF points
    confidence: float                    # 0.0–1.0
    extraction_method: str               # "camelot_lattice"|"camelot_stream"|"plumber"|"ocr"
    column_semantics: dict[str, str] = field(default_factory=dict)
    keywords: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Structured row/column key-value facts. Each entry:
    #   {"row_label": str, "column_header": str, "value": str,
    #    "units": str, "page": int}
    # Built by ``table_engine.processors.cells_builder.build_cells`` after
    # cleaning. Used by the QA serializer as the primary table representation
    # so the LLM never depends on grid alignment.
    cells: list[dict[str, Any]] = field(default_factory=list)
    # Per-row hierarchy metadata, one dict per data row in ``rows`` and in the
    # same order. Each dict carries:
    #   {"indent_level": int,            # 0 = top, ≥1 = nested
    #    "row_type": "leaf" | "subtotal" | "grand_total" | "header",
    #    "parent_path": list[str]}       # ancestor labels, outermost first
    # Built by ``table_engine.processors.hierarchy_tagger.tag_hierarchy``.
    # Empty list when the tagger has not run or the table has no rows.
    row_meta: list[dict[str, Any]] = field(default_factory=list)
    # Header-keyed view of ``rows``: each entry is a dict mapping header to
    # cell value. Derived from ``headers + rows`` by ``compute_rows_keyed``;
    # populated alongside ``cells`` in ``TableEngine._enrich_table``. Acts as
    # a fallback for QA rendering when the richer ``cells`` view is empty
    # (e.g. tables that bypass cells_builder). Empty list otherwise.
    rows_keyed: list[dict[str, str]] = field(default_factory=list)
    # Financial-statement view tag for Indian filings. ``"standalone"`` or
    # ``"consolidated"`` when detected from the title / headers / row labels;
    # ``None`` when the table is not view-bearing (e.g. a generic operational
    # table) or when no signal is available. Set by
    # ``table_engine.processors.semantic_tagger.tag_view``.
    view: str | None = None

    # ── Serialisation ──────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_id":          self.table_id,
            "page_number":       self.page_number,
            "title":             self.title,
            "headers":           self.headers,
            "rows":              self.rows,
            "units":             self.units,
            "bbox":              self.bbox,
            "confidence":        round(self.confidence, 4),
            "extraction_method": self.extraction_method,
            "column_semantics":  self.column_semantics,
            "keywords":          self.keywords,
            "metadata":          self.metadata,
            "cells":             self.cells,
            "row_meta":          self.row_meta,
            "rows_keyed":        self.rows_keyed,
            "view":              self.view,
        }

    # ── Factories ──────────────────────────────────────────────────────────────

    @staticmethod
    def from_camelot(camelot_table: Any, page_num: int, idx: int) -> "ExtractedTable":
        """Build an ExtractedTable from a camelot Table object."""
        import pandas as pd  # noqa: PLC0415

        df: pd.DataFrame = camelot_table.df
        raw_rows = df.values.tolist()

        # Confidence from camelot parsing_report (0–100 scale).
        report = getattr(camelot_table, "parsing_report", {}) or {}
        raw_acc = report.get("accuracy", 70.0)
        method_conf = 0.95 if getattr(camelot_table, "_flavor", "lattice") == "lattice" else 0.75
        confidence = min(method_conf, float(raw_acc) / 100.0)

        # Bbox: camelot stores in PDF coordinates (origin bottom-left) — convert to top-left.
        page_height = _camelot_page_height(camelot_table)
        c_bbox = list(camelot_table._bbox)  # (x1, y1, x2, y2) bottom-left origin
        if page_height:
            bbox = [c_bbox[0], page_height - c_bbox[3], c_bbox[2], page_height - c_bbox[1]]
        else:
            bbox = c_bbox

        flavor = getattr(camelot_table, "_flavor", "lattice")
        method = f"camelot_{flavor}"

        return ExtractedTable(
            table_id=f"tbl_{page_num:03d}_{idx:02d}",
            page_number=page_num,
            title="",
            headers=[],
            rows=[[str(c) for c in row] for row in raw_rows],
            units="",
            bbox=bbox,
            confidence=confidence,
            extraction_method=method,
            metadata={
                "col_count": len(df.columns),
                "row_count": len(df),
                "raw_accuracy": raw_acc,
            },
        )

    @staticmethod
    def from_plumber(plumber_table: Any, page_num: int, idx: int,
                     strategy: str = "lines") -> "ExtractedTable":
        """Build an ExtractedTable from a pdfplumber Table object."""
        try:
            raw_rows = plumber_table.extract() or []
        except Exception:
            raw_rows = []

        cleaned = [[_clean_cell(c) for c in row] for row in raw_rows]
        bbox = list(plumber_table.bbox) if plumber_table.bbox else [0.0, 0.0, 0.0, 0.0]
        col_count = max((len(r) for r in cleaned), default=0)

        return ExtractedTable(
            table_id=f"tbl_{page_num:03d}_{idx:02d}",
            page_number=page_num,
            title="",
            headers=[],
            rows=cleaned,
            units="",
            bbox=bbox,
            confidence=0.70,
            extraction_method="plumber",
            metadata={
                "col_count": col_count,
                "row_count": len(cleaned),
                "plumber_strategy": strategy,
            },
        )


# ── Helpers ────────────────────────────────────────────────────────────────────

def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())


def compute_rows_keyed(headers: list[str], rows: list[list[str]]) -> list[dict[str, str]]:
    """Zip headers onto each row to produce a list of header->value dicts.

    Used by the QA serializer when ``cells`` (the richer key-value view built
    by ``cells_builder``) is empty. Skips fully blank rows. When a row has
    fewer cells than headers, missing cells become ``""``; when a row has
    more cells than headers, extras are dropped — both happen on
    misaligned-grid extractions and would otherwise crash the dict zip.
    """
    if not headers:
        return []
    width = len(headers)
    out: list[dict[str, str]] = []
    for row in rows:
        if not any(cell.strip() for cell in row):
            continue
        padded = list(row[:width]) + [""] * max(0, width - len(row))
        out.append({headers[i]: padded[i] for i in range(width)})
    return out


def _camelot_page_height(table: Any) -> float | None:
    """Extract page height from camelot table for bbox coordinate conversion."""
    try:
        return float(table._page.dimensions[1])
    except Exception:
        return None
