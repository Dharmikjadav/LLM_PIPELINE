"""
Multi-row header detection for extracted tables.

Strategy (applied in order):
1. First row is all-text  → single header row.
2. First two rows, row2 looks like sub-headers of row1 → merge with "/".
3. No good header row found → auto-generate "col_0", "col_1", ...
"""

from __future__ import annotations

import re

# Regex that matches a "purely numeric" cell (numbers, punctuation, currency).
_NUMERIC_RE = re.compile(r"^\s*[-+]?[\d.,]+\s*%?\s*$")

# Fraction of cells that must be numeric for a row to be considered "data".
_NUMERIC_THRESHOLD = 0.3


def detect_headers(
    raw_rows: list[list[str]],
) -> tuple[list[str], list[list[str]]]:
    """Detect header row(s) and separate them from data rows.

    Args:
        raw_rows: All rows as extracted (strings).

    Returns:
        (headers, data_rows) — headers is a flat list of column names.
    """
    if not raw_rows:
        return [], []

    # Ensure all rows are the same width (pad short rows).
    max_width = max(len(r) for r in raw_rows)
    padded = [_pad(row, max_width) for row in raw_rows]

    row0 = padded[0]

    if _is_header_row(row0):
        if len(padded) >= 2 and _is_sub_header(row0, padded[1]):
            # Merge two header rows.
            headers = _merge_headers(row0, padded[1])
            return headers, padded[2:]
        return row0, padded[1:]

    # No usable header row — auto-generate column names.
    headers = [f"col_{i}" for i in range(max_width)]
    return headers, padded


def _pad(row: list[str], width: int) -> list[str]:
    return row + [""] * (width - len(row))


def _is_header_row(row: list[str]) -> bool:
    """Return True if the majority of cells are text (not numeric)."""
    non_empty = [c for c in row if c.strip()]
    if not non_empty:
        return False
    numeric_count = sum(1 for c in non_empty if _NUMERIC_RE.match(c))
    return numeric_count / len(non_empty) < _NUMERIC_THRESHOLD


def _is_sub_header(row1: list[str], row2: list[str]) -> bool:
    """Return True if row2 looks like a second header line under row1."""
    if not _is_header_row(row2):
        return False
    # At least one cell in row2 must be non-empty where row1 is empty
    # (typical grouped header pattern) — OR row2 must be all-text like row1.
    r1_empty = {i for i, c in enumerate(row1) if not c.strip()}
    r2_filled = {i for i, c in enumerate(row2) if c.strip()}
    return bool(r1_empty & r2_filled)


def _merge_headers(row1: list[str], row2: list[str]) -> list[str]:
    """Merge two header rows into one.

    Cells where row1 has text and row2 is empty → keep row1 value.
    Cells where row1 is empty and row2 has text → keep row2 value.
    Both have text → "row1 / row2".
    """
    merged: list[str] = []
    for c1, c2 in zip(row1, row2):
        c1, c2 = c1.strip(), c2.strip()
        if c1 and c2:
            merged.append(f"{c1} / {c2}")
        else:
            merged.append(c1 or c2)
    return merged
