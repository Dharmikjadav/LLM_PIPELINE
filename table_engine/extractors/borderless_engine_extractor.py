"""
Adapter: ``borderless_engine`` → ``ExtractedTable``.

The ``borderless_engine`` package does coordinate-aware reconstruction
(word bboxes → row/column clustering → multi-line cell merge → headers).
It returns ``BorderlessTable`` objects in its own shape, designed for the
region_router layer.

The table_engine cascade speaks ``ExtractedTable``. This module is the
thin bridge — it calls the borderless_engine pipeline and projects each
returned table into the table_engine model so the rest of the cascade
(dedup, title detection, header / units / cells, validation, semantic
tagging) treats the result identically to a camelot- or plumber-sourced
table.

Why not skip the bridge and use BorderlessTable everywhere?
───────────────────────────────────────────────────────────
ExtractedTable is the contract every existing table consumer reads —
``kpi_engine``, ``qa_engine.context.table_serializer``, the merge stage,
sector discovery, the unified page JSON. Forcing every one of them to
also speak BorderlessTable would be a large fan-out for a small
benefit. Keeping the bridge tight (one adapter function) is safer.
"""

from __future__ import annotations

import warnings
from typing import Any

from table_engine import config
from table_engine.models.table_data import ExtractedTable


def extract_with_borderless_engine(
    pdf_path: str, pages: list[int], prefer_ocr: bool = False,
) -> list[ExtractedTable]:
    """Run the borderless_engine on each page and return ExtractedTables.

    No region detector is registered — the engine's whole-page fallback
    runs. That's correct here because the table_engine cascade already
    discovered no tables via camelot+plumber and we want to try
    coordinate-aware reconstruction on whatever sits on the page.

    Returns an empty list on any failure or when no qualifying tables
    emerge (e.g. prose page, sparse text, no column structure).
    """
    if not pages:
        return []
    try:
        from borderless_engine import BorderlessPipeline  # noqa: PLC0415
    except ImportError as exc:                              # pragma: no cover
        warnings.warn(
            f"[table_engine/borderless_engine] not installed: {exc}"
        )
        return []

    pipeline = BorderlessPipeline(
        finders=[],          # no region detection — whole-page fallback
        prefer_ocr=prefer_ocr,
        output_dir=None,     # disable per-table on-disk persistence here;
                             # table_engine writes the unified JSON later
        verbose=False,
    )

    out: list[ExtractedTable] = []
    for page_num in pages:
        try:
            tables = pipeline.reconstruct_page(pdf_path, page_num)
        except Exception as exc:
            warnings.warn(
                f"[borderless_engine] page {page_num}: pipeline failed — {exc}"
            )
            continue
        for idx, bt in enumerate(tables):
            try:
                out.append(_to_extracted_table(bt, page_num, idx))
            except Exception as exc:                       # pragma: no cover
                warnings.warn(
                    f"[borderless_engine] page {page_num} table {idx} "
                    f"projection failed: {exc}"
                )
    return out


def _to_extracted_table(bt: Any, page_num: int, idx: int) -> ExtractedTable:
    """Project a ``BorderlessTable`` into an ``ExtractedTable``.

    Confidence is capped at the project-wide method ceiling for
    ``borderless_engine`` (declared in ``table_engine/config.py``) so
    the deduplicator deterministically prefers camelot / plumber when
    they overlap the same bbox. Internal diagnostic fields are stashed
    in ``metadata`` for downstream debuggers.
    """
    method_cap = config.METHOD_CONFIDENCE.get("borderless_engine", 0.65)
    confidence = min(float(bt.confidence), method_cap)

    n_cols = (
        len(bt.headers) if bt.headers
        else (len(bt.rows[0]) if bt.rows else 0)
    )

    metadata: dict[str, Any] = {
        "col_count":         n_cols,
        "row_count":         len(bt.rows),
        "source":            bt.source,
        "column_edges":      list(bt.column_edges),
        "n_visual_rows":     bt.n_visual_rows,
        "n_logical_rows":    bt.n_logical_rows,
        "multi_line_cells":  bt.multi_line_cells,
        "extractor":         "borderless_engine",
    }

    return ExtractedTable(
        table_id           = f"tbl_{page_num:03d}_{idx:02d}",
        page_number        = page_num,
        title              = "",                       # detect_table_title fills this later
        headers            = list(bt.headers),
        rows               = [list(r) for r in bt.rows],
        units              = "",
        bbox               = [float(x) for x in bt.bbox],
        confidence         = confidence,
        extraction_method  = "borderless_engine",
        metadata           = metadata,
    )


__all__ = ["extract_with_borderless_engine"]
