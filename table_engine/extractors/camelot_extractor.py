"""
Camelot-based table extractor — lattice (bordered) and stream (borderless) modes.

Camelot is the most accurate extractor for PDF tables with visible borders.
Stream mode handles borderless tables that rely on whitespace alignment.

Both functions accept a list of 1-based page numbers and return ExtractedTable
instances ready for the deduplication and processing pipeline.

Lattice mode runs a 3-scale sweep (line_scale = 15, 25, 40) and picks the
highest-quality result per page. The default ``LATTICE_LINE_SCALE`` value
sometimes collapses an entire multi-column table into one melted cell with
embedded newlines (col_count=2, identical strings repeated across every row);
the sweep + shape scoring eliminates that failure mode.
"""

from __future__ import annotations

import warnings
from typing import Any

from table_engine import config
from table_engine.models.table_data import ExtractedTable


# Line-scale candidates for the lattice sweep. Lower = more aggressive line
# detection (helps thick / faint borders); higher = stricter (helps tables
# whose internal text contains line-like glyphs).
_LATTICE_SCALES: tuple[int, ...] = (15, 25, 40)


# One-time runtime check. Camelot lattice needs Ghostscript installed at
# the OS level (not a Python package); when it's missing every extraction
# call fails with "Can not find Ghostscript DLL in registry". We detect
# the failure once and short-circuit subsequent calls so the terminal
# doesn't get spammed with one warning per page per scale (3x amplification).
_GHOSTSCRIPT_OK: bool | None = None


def _pages_str(pages: list[int]) -> str:
    """Convert [1, 3, 5] → "1,3,5" for Camelot's pages argument."""
    return ",".join(str(p) for p in pages)


def _import_camelot() -> Any:
    try:
        import camelot  # noqa: PLC0415
        return camelot
    except ImportError as exc:
        raise ImportError(
            "camelot-py is not installed. Run: pip install camelot-py[cv]"
        ) from exc


def _ghostscript_unavailable(exc: Exception) -> bool:
    """Return True when ``exc`` is the 'Ghostscript missing' error."""
    msg = str(exc)
    return ("Ghostscript" in msg and "registry" in msg) or "ghostscript" in msg.lower()


def _shape_score(et: ExtractedTable) -> float:
    """Heuristic quality score; higher = better extraction.

    Penalises the corruption signature where an entire table is melted into
    one cell with many embedded newlines AND a column count below 3.
    """
    rows = et.rows or []
    cols = et.metadata.get("col_count", 0) or (max((len(r) for r in rows), default=0))
    raw_acc = float(et.metadata.get("raw_accuracy", 0.0))

    cell_count = sum(len(r) for r in rows) or 1
    newline_total = sum(c.count("\n") for r in rows for c in r)
    empty_total = sum(1 for r in rows for c in r if not c.strip())

    nl_avg = newline_total / cell_count
    empty_frac = empty_total / cell_count

    score = 0.0
    score += 10.0 if cols >= 3 else 0.0
    score +=  5.0 if len(rows) >= 2 else 0.0
    score += raw_acc / 10.0
    score -= nl_avg * 5.0
    score -= empty_frac * 3.0
    return score


def _is_corrupted(et: ExtractedTable) -> bool:
    """Detect the melted-table failure: ≤2 columns AND first cell holds many newlines."""
    rows = et.rows or []
    if not rows or not rows[0]:
        return False
    cols = et.metadata.get("col_count", 0) or len(rows[0])
    if cols >= 3:
        return False
    first = rows[0][0] if rows[0] else ""
    return first.count("\n") >= 3


def _convert_one(tbl: Any, page_num: int, idx: int, flavor: str) -> ExtractedTable:
    et = ExtractedTable.from_camelot(tbl, page_num, idx)
    et._flavor = flavor  # type: ignore[attr-defined]
    et.extraction_method = f"camelot_{flavor}"
    return et


def extract_lattice(pdf_path: str, pages: list[int]) -> list[ExtractedTable]:
    """Extract tables using Camelot lattice mode (ruled / bordered tables).

    Runs camelot at ``_LATTICE_SCALES`` and groups results by (page, table_index).
    For each group the highest-scoring candidate wins and corrupted candidates
    are dropped entirely.

    Short-circuits silently on machines where Ghostscript is not installed
    (Camelot lattice's hard dependency). The pipeline still extracts tables
    via stream + pdfplumber; lattice quality is just unavailable until the
    user installs Ghostscript.
    """
    global _GHOSTSCRIPT_OK
    if not pages or _GHOSTSCRIPT_OK is False:
        return []

    camelot = _import_camelot()
    candidates: list[ExtractedTable] = []

    for scale in _LATTICE_SCALES:
        if _GHOSTSCRIPT_OK is False:
            break  # second / third scale would just fail the same way
        try:
            tables = camelot.read_pdf(
                pdf_path,
                flavor="lattice",
                pages=_pages_str(pages),
                line_scale=scale,
                copy_text=config.LATTICE_COPY_TEXT,
                shift_text=config.LATTICE_SHIFT_TEXT,
            )
        except Exception as exc:
            if _ghostscript_unavailable(exc):
                if _GHOSTSCRIPT_OK is None:
                    warnings.warn(
                        "[camelot lattice] Ghostscript not installed — bordered "
                        "tables will be extracted via camelot stream + pdfplumber "
                        "only (lower accuracy on financial schedules). Install "
                        "from https://www.ghostscript.com/releases/gsdnld.html "
                        "and restart your terminal to enable lattice mode."
                    )
                _GHOSTSCRIPT_OK = False
                return []
            warnings.warn(f"[camelot lattice scale={scale}] pages={pages}: {exc}")
            continue

        for i, tbl in enumerate(tables):
            try:
                et = _convert_one(tbl, tbl.page, i, "lattice")
                if _is_corrupted(et):
                    continue
                et.metadata["lattice_scale"] = scale
                candidates.append(et)
            except Exception as exc:
                warnings.warn(
                    f"[camelot lattice scale={scale}] table {i}: convert failed — {exc}"
                )

    # Group by (page, table-on-page index) — camelot emits tables in document
    # order, so the i-th table on a page is the same physical table at every
    # scale. Use a per-scale per-page counter so the same physical table from
    # different scales lands in one bucket.
    groups: dict[tuple[int, int], list[ExtractedTable]] = {}
    for scale in _LATTICE_SCALES:
        per_page: dict[int, int] = {}
        for et in candidates:
            if et.metadata.get("lattice_scale") != scale:
                continue
            local = per_page.get(et.page_number, 0)
            groups.setdefault((et.page_number, local), []).append(et)
            per_page[et.page_number] = local + 1

    return [max(group, key=_shape_score) for group in groups.values()]


def extract_stream(pdf_path: str, pages: list[int]) -> list[ExtractedTable]:
    """Extract tables using Camelot stream mode (borderless / whitespace tables).

    Args:
        pdf_path: Absolute path to the PDF file.
        pages:    1-based page numbers to process.

    Returns:
        List of ExtractedTable instances (may be empty on failure).
    """
    if not pages:
        return []

    camelot = _import_camelot()
    results: list[ExtractedTable] = []

    kwargs: dict[str, Any] = {
        "flavor": "stream",
        "pages":  _pages_str(pages),
        "edge_tol": config.STREAM_EDGE_TOL,
        "row_tol":  config.STREAM_ROW_TOL,
    }
    if config.STREAM_COLUMNS is not None:
        kwargs["columns"] = config.STREAM_COLUMNS

    try:
        tables = camelot.read_pdf(pdf_path, **kwargs)
    except Exception as exc:
        warnings.warn(f"[camelot stream] pages={pages}: {exc}")
        return []

    for i, tbl in enumerate(tables):
        try:
            page_num = tbl.page
            et = ExtractedTable.from_camelot(tbl, page_num, i)
            et.extraction_method = "camelot_stream"
            et.confidence = min(et.confidence, config.METHOD_CONFIDENCE["camelot_stream"])
            results.append(et)
        except Exception as exc:
            warnings.warn(f"[camelot stream] table {i}: convert failed — {exc}")

    return results
