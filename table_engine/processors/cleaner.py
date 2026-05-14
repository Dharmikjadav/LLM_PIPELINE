"""
Cell-level and table-level value cleaning for financial PDFs.

Normalises:
- Currency symbols        "$1,234"  → "1234"
- Thousands separators    "1,234"   → "1234"
- Whitespace in percent   "18 %"    → "18%"
- Financial negatives     "(5,000)" → "-5000"
- Dash placeholders       "—"       → ""
- N/A variants            "N/A"     → ""
"""

from __future__ import annotations

import re

from table_engine.models.table_data import ExtractedTable

# Ordered list of (pattern, replacement) applied left-to-right.
_CLEAN_RULES: list[tuple[re.Pattern, str]] = [
    # Financial negative: "(5,000)" or "(5000)" → "-5000"
    (re.compile(r"^\((\d[\d,.]*)\)$"),          r"-\1"),
    # Currency prefix: "$", "₹", "€", "£", "¥"
    (re.compile(r"[$₹€£¥]\s*"),                 ""),
    # Thousands separator: 1,234,567 → 1234567 (only between digits)
    (re.compile(r"(?<=\d),(?=\d{3})"),           ""),
    # Trailing/leading whitespace around percent
    (re.compile(r"\s+%"),                        "%"),
    # Dash-only cells (em-dash, en-dash, hyphen sequences)
    (re.compile(r"^\s*[—–\-]+\s*$"),             ""),
    # N/A variants
    (re.compile(r"^N\s*/?\s*A$", re.I),          ""),
    # Collapse internal whitespace
    (re.compile(r"\s{2,}"),                      " "),
]


def clean_value(v: str) -> str:
    """Apply all cleaning rules to a single cell value."""
    v = v.strip()
    for pattern, replacement in _CLEAN_RULES:
        v = pattern.sub(replacement, v)
    return v.strip()


def clean_row(row: list[str]) -> list[str]:
    """Clean every cell in a row."""
    return [clean_value(cell) for cell in row]


def clean_table(table: ExtractedTable) -> ExtractedTable:
    """Return the table with headers and all rows cleaned in-place."""
    table.headers = [clean_value(h) for h in table.headers]
    table.rows = [clean_row(row) for row in table.rows]
    fill_spanned_headers(table)
    return table


def fill_spanned_headers(table: ExtractedTable) -> None:
    """Forward-fill empty header cells from the preceding non-empty cell.

    Camelot/pdfplumber routinely emit a spanning header like
    ``["FY21", "", "", "", "FY20", "", "", ""]`` where "FY21" actually
    spans 4 quarter columns. Without filling, ``Q2`` and ``Q3`` lose
    their period attribution at the LLM stage. This forward-fill mirrors
    the visual span: each empty cell inherits the value to its left until
    a new non-empty cell appears.

    Heuristics:
      * Only fills empty cells (whitespace counts as empty).
      * Stops filling at numeric cells — those are values, not headers.
      * Only runs when ≥30% of cells are empty AND ≥1 non-empty cell exists.
    """
    if not table.headers:
        return
    n = len(table.headers)
    empties = sum(1 for h in table.headers if not h.strip())
    if n == 0 or empties == 0:
        return
    if empties / n < 0.30:
        return                                   # likely already correct

    last_filled = ""
    new_headers: list[str] = []
    for h in table.headers:
        cell = h.strip()
        if cell:
            # Don't propagate numeric values as if they were spanning labels.
            if _looks_numeric(cell):
                new_headers.append(cell)
                last_filled = ""
            else:
                new_headers.append(cell)
                last_filled = cell
        else:
            new_headers.append(last_filled)
    table.headers = new_headers


def _looks_numeric(cell: str) -> bool:
    """True if the cell is a plain number / percentage / currency value."""
    s = cell.strip().replace(",", "").replace("%", "").replace("(", "-").replace(")", "")
    s = s.replace("$", "").replace("₹", "").replace("€", "").replace("£", "").replace("¥", "").strip()
    if not s:
        return False
    try:
        float(s)
        return True
    except ValueError:
        return False
