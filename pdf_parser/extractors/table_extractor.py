"""
Table extraction using pdfplumber.

pdfplumber's find_tables() locates ruled tables via line-detection.
Each table's cell data is cleaned, headers are inferred from the first row
when it looks textual (no numeric-only cells), and the bounding box is
stored for spatial reference during tree indexing.
"""

from __future__ import annotations

import re
import warnings
from typing import Any

from pdf_parser import config
from pdf_parser.models.page_data import TableData


def extract_tables(plumber_page: Any, page_number: int) -> list[TableData]:
    """Extract all tables from a pdfplumber page object.

    Args:
        plumber_page: A pdfplumber Page instance.
        page_number:  1-based page number (stored in each TableData).

    Returns:
        List of TableData instances (may be empty).
    """
    results: list[TableData] = []

    try:
        table_settings = {
            "vertical_strategy": "lines",
            "horizontal_strategy": "lines",
            "snap_tolerance": config.TABLE_SNAP_TOLERANCE,
            "join_tolerance": config.TABLE_JOIN_TOLERANCE,
        }
        found_tables = plumber_page.find_tables(table_settings)
    except Exception as exc:
        warnings.warn(f"Page {page_number}: table detection failed — {exc}")
        return results

    for tbl in found_tables:
        try:
            raw_rows: list[list[str | None]] = tbl.extract()
        except Exception as exc:
            warnings.warn(f"Page {page_number}: table extract() failed — {exc}")
            continue

        if not raw_rows:
            continue

        # Clean cell values.
        cleaned_rows = [
            [_clean_cell(cell) for cell in row]
            for row in raw_rows
        ]

        # Infer headers from the first row if it looks like labels (no numeric-only cells).
        if cleaned_rows and _looks_like_header(cleaned_rows[0]):
            headers = cleaned_rows[0]
            data_rows = cleaned_rows[1:]
        else:
            headers = [f"col_{i}" for i in range(len(cleaned_rows[0]))] if cleaned_rows else []
            data_rows = cleaned_rows

        bbox = list(tbl.bbox) if tbl.bbox else [0.0, 0.0, 0.0, 0.0]

        results.append(TableData(
            headers=headers,
            rows=data_rows,
            bbox=bbox,
            page_number=page_number,
        ))

    return results


_NUMERIC_RE = re.compile(r"^\s*[\d.,\-+%$€£¥]+\s*$")


def _clean_cell(value: str | None) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())


def _looks_like_header(row: list[str]) -> bool:
    """Return True if *row* appears to be a header row (text labels, not numbers)."""
    if not row:
        return False
    numeric_count = sum(1 for cell in row if _NUMERIC_RE.match(cell))
    # If more than half the non-empty cells are purely numeric, not a header.
    non_empty = [c for c in row if c]
    if not non_empty:
        return False
    return numeric_count / len(non_empty) < 0.5
