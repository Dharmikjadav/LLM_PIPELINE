"""
Enhanced pdfplumber extractor.

Tries "lines" strategy first (best for tables with visible rule lines), then
falls back to "text" strategy (whitespace-based alignment) when lines yields
nothing.  This is an improvement over the basic extractor in pdf_parser/.
"""

from __future__ import annotations

import warnings

from table_engine import config
from table_engine.models.table_data import ExtractedTable


def extract_with_plumber(pdf_path: str, pages: list[int]) -> list[ExtractedTable]:
    """Extract tables from the given pages using pdfplumber.

    Args:
        pdf_path: Absolute path to the PDF file.
        pages:    1-based page numbers to process.

    Returns:
        List of ExtractedTable instances (may be empty).
    """
    if not pages:
        return []

    try:
        import pdfplumber  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("pdfplumber is not installed. Run: pip install pdfplumber") from exc

    results: list[ExtractedTable] = []

    try:
        pdf = pdfplumber.open(pdf_path)
    except Exception as exc:
        warnings.warn(f"[plumber] cannot open {pdf_path}: {exc}")
        return []

    with pdf:
        for page_num in pages:
            idx = page_num - 1  # 0-based
            if idx < 0 or idx >= len(pdf.pages):
                continue
            plumber_page = pdf.pages[idx]
            page_tables = _extract_page(plumber_page, page_num)
            results.extend(page_tables)

    return results


def _extract_page(plumber_page: object, page_num: int) -> list[ExtractedTable]:
    """Try lines strategy, then text strategy if lines finds nothing."""
    tables: list[ExtractedTable] = []

    for strategy, label in [("lines", "lines"), ("text", "text")]:
        settings = {
            "vertical_strategy":   strategy,
            "horizontal_strategy": strategy,
            "snap_tolerance":      config.SNAP_TOLERANCE,
            "join_tolerance":      config.JOIN_TOLERANCE,
        }
        try:
            found = plumber_page.find_tables(settings)  # type: ignore[attr-defined]
        except Exception as exc:
            warnings.warn(f"[plumber/{label}] page {page_num}: find_tables failed — {exc}")
            continue

        for i, tbl in enumerate(found):
            try:
                et = ExtractedTable.from_plumber(tbl, page_num, i, strategy=label)
                if et.rows:
                    tables.append(et)
            except Exception as exc:
                warnings.warn(f"[plumber/{label}] page {page_num} table {i}: {exc}")

        if tables:
            # Lines strategy succeeded — skip text fallback.
            break

    return tables
