"""Build {row_label, column_header, value} facts from a cleaned ExtractedTable.

The QA serializer reads these facts instead of the raw grid. Each fact is
self-describing, so the LLM can never be misled by column drift or merged
cells. Run this AFTER ``clean_table`` (so cells are already normalized) and
BEFORE ``tag_table`` (semantic tagging is independent of cell-level facts).
"""

from __future__ import annotations

import re
from typing import Any

from table_engine.models.table_data import ExtractedTable
from table_engine.processors.cleaner import _looks_numeric

_ROW_LABEL_NUMERIC_THRESHOLD = 0.30

_CURRENCY_SYMBOLS = "$₹€£¥"
_CURRENCY_UNIT_KEYWORDS = (
    "million", "billion", "trillion", "lakh", "lakhs",
    "crore", "crores", "thousand", "thousands", "mn", "bn",
)
_NUMERIC_SHAPE_RE = re.compile(r"^[\s\-+()$₹€£¥]*[\d.,]+\s*%?\s*[)]?[\s\-+]*$")


def build_cells(table: ExtractedTable) -> list[dict[str, Any]]:
    """Return one fact per non-empty data cell.

    Each fact:
        {"row_label": str, "column_header": str, "value": str,
         "units": str, "page": int}

    Behaviour
    ---------
    * If headers[0] is empty (or missing) AND column 0 is mostly non-numeric
      text, column 0 is treated as the **row-label column**. Its values become
      ``row_label``s; remaining cells emit one fact per column.
    * Otherwise the row's first non-empty cell is reused as the row label and
      every cell (including column 0) emits a fact against its column header.
    * Empty values, lone punctuation, and the row-label cell itself never emit.
    """
    headers = list(table.headers or [])
    rows = list(table.rows or [])
    if not rows:
        return []

    # Pad rows to the header width so column lookups never out-of-range.
    width = max(len(headers), max((len(r) for r in rows), default=0))
    headers = headers + [""] * (width - len(headers))
    padded_rows = [list(r) + [""] * (width - len(r)) for r in rows]

    has_label_col = _detect_row_label_column(headers, padded_rows)

    facts: list[dict[str, Any]] = []
    for row in padded_rows:
        row_label = _row_label(row, has_label_col)
        if not row_label:
            continue
        start = 1 if has_label_col else 0
        for col_idx in range(start, width):
            value = (row[col_idx] or "").strip()
            if not value or _is_punct_only(value):
                continue
            header = (headers[col_idx] or "").strip()
            if not header:
                # Without a header the fact is meaningless to the LLM.
                continue
            value_numeric, value_type = _classify_value(
                value, table.units, header
            )
            fact: dict[str, Any] = {
                "row_label":     row_label,
                "column_header": header,
                "value":         value,
                "units":         (table.units or "").strip(),
                "page":          int(table.page_number),
                "value_type":    value_type,
            }
            if value_numeric is not None:
                fact["value_numeric"] = value_numeric
            facts.append(fact)
    return facts


def _classify_value(
    value: str,
    table_units: str,
    column_header: str,
) -> tuple[float | None, str]:
    """Return ``(numeric_value, value_type)`` for a cell.

    ``value_type`` is one of ``"percent"``, ``"currency"``, ``"number"``,
    ``"text"``. ``numeric_value`` is the float interpretation when the
    cell holds a parseable number, else ``None`` (so downstream KPI / total
    reconciliation can do arithmetic without re-parsing strings).
    """
    s = (value or "").strip()
    if not s or not _NUMERIC_SHAPE_RE.match(s):
        return None, "text"

    # Track signal flags before stripping so type detection is reliable.
    is_percent = "%" in s
    has_currency_symbol = any(c in s for c in _CURRENCY_SYMBOLS)
    haystack = f"{table_units} {column_header}".lower()
    has_currency_unit = any(k in haystack for k in _CURRENCY_UNIT_KEYWORDS)

    cleaned = s
    cleaned = re.sub(rf"[{_CURRENCY_SYMBOLS}]", "", cleaned)
    cleaned = cleaned.replace(",", "").replace("%", "").replace(" ", "")
    # Parenthesised negatives: "(5,000)" → "-5000".
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = "-" + cleaned[1:-1]
    cleaned = cleaned.strip("+")

    try:
        num = float(cleaned)
    except ValueError:
        return None, "text"

    if is_percent:
        return num, "percent"
    if has_currency_symbol or has_currency_unit:
        return num, "currency"
    return num, "number"


def _detect_row_label_column(headers: list[str], rows: list[list[str]]) -> bool:
    """Return True when column 0 looks like text row labels, not data."""
    if not rows:
        return False
    if headers and headers[0].strip():
        return False
    col0 = [(r[0] or "").strip() for r in rows]
    non_empty = [c for c in col0 if c]
    if not non_empty:
        return False
    numeric = sum(1 for c in non_empty if _looks_numeric(c))
    return (numeric / len(non_empty)) < _ROW_LABEL_NUMERIC_THRESHOLD


def _row_label(row: list[str], has_label_col: bool) -> str:
    if has_label_col:
        return (row[0] or "").strip()
    for cell in row:
        s = (cell or "").strip()
        if s and not _looks_numeric(s):
            return s
    return ""


def _is_punct_only(value: str) -> bool:
    s = value.strip()
    return bool(s) and not any(ch.isalnum() for ch in s)
