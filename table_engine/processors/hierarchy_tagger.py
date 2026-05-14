"""Tag balance-sheet-style hierarchy on every row of an :class:`ExtractedTable`.

Why
───
Indian biopharma annual reports publish balance sheets and revenue
breakdowns as multi-level tables. After ``camelot`` / ``pdfplumber``
extract the grid, every row becomes a flat ``list[str]`` and the
parent / child relationship is lost::

    Particulars                                  FY24     FY23
    Non-current assets                                          ← header
        Property, plant and equipment           1,234    1,100   ← leaf, parent="Non-current assets"
        Capital work-in-progress                  234      210   ← leaf
    Total non-current assets                    1,468    1,310   ← subtotal of "Non-current assets"
    Current assets                                              ← header
        Inventories                               567      540   ← leaf
        Trade receivables                         890      812   ← leaf
    Total current assets                        1,457    1,352   ← subtotal
    TOTAL ASSETS                                2,925    2,662   ← grand_total

KPI rules that compute "R&D / Revenue" or "Domestic / Total" need to
know that "Total non-current assets" is *the sum* of its children, not
another leaf row that should be included in totals again. They also
need the parent path so the rule can answer "find the leaf row whose
parent is `Property, plant and equipment` under the standalone view".

What this module produces
─────────────────────────
For every row in :pyattr:`ExtractedTable.rows`, one entry in
:pyattr:`ExtractedTable.row_meta`::

    {
        "indent_level": 0..N,                              # leading-space depth
        "row_type":     "header"|"leaf"|"subtotal"|"grand_total",
        "parent_path":  list[str]                          # ancestor labels
    }

The detector is purely textual: it reads the first column for indent
and label heuristics, and the rest of the row for "is this row numeric"
checks. It does NOT consult font boxes; pdfplumber and camelot already
collapse layout to whitespace + cell strings, so any indent recovery
must come from the cell text itself.

Heuristics (in order of precedence)
───────────────────────────────────
1. **header**  — row[0] is non-empty AND every other column is empty
                 OR row[0] matches a known section keyword
                 ("ASSETS", "LIABILITIES", "EQUITY", "Non-current",
                 "Current", etc.) AND no numeric value appears in the
                 row.
2. **grand_total** — row[0] starts with ``TOTAL`` (uppercase) OR matches
                     phrases like ``"Total equity and liabilities"`` /
                     ``"TOTAL ASSETS"`` and indent_level == 0.
3. **subtotal** — row[0] starts with case-insensitive ``Total`` /
                  ``Sub-total`` / ``Sub total`` and is NOT a grand_total.
4. **leaf**    — anything else with at least one numeric cell.

Parent path is computed by walking back through previously-emitted rows
and collecting the most recent ``header`` at every indent level
strictly shallower than the current row.
"""

from __future__ import annotations

import re
from typing import Any

from table_engine.models.table_data import ExtractedTable

# ── Patterns ─────────────────────────────────────────────────────────────────

# A cell value is numeric when, after stripping currency symbols and
# percent signs, it parses as a comma-grouped decimal. Negative numbers in
# parens ("(1,234)") are common in Indian filings.
_NUMERIC_RE = re.compile(
    r"^\s*[-+]?\(?\s*[-+]?[\d.,]+\s*\)?\s*%?\s*$"
)

# Section keywords that almost always introduce a header (no values in
# the row, just a label).
_HEADER_KEYWORDS = (
    "assets", "liabilities", "equity", "non-current", "current",
    "shareholders", "particulars", "income", "expenses",
    "revenue from operations", "other income",
)

# Grand-total phrases. Match by *exact* prefix on a normalised label so
# we don't wrongly catch "Total revenue from operations" as a grand
# total — that's a subtotal under Income.
_GRAND_TOTAL_PHRASES = (
    "total assets",
    "total equity and liabilities",
    "total liabilities",
    "total equity",
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _is_numeric(cell: str) -> bool:
    if not cell:
        return False
    return bool(_NUMERIC_RE.match(cell.strip()))


def _row_has_numeric(row: list[str]) -> bool:
    return any(_is_numeric(c) for c in row[1:])


def _indent_level(label_cell: str) -> int:
    """Translate leading whitespace into a discrete indent level.

    Two-space increments are the most common in Indian-AR PDFs after
    pdfplumber extraction; single-space indents do appear in some
    camelot output. We bucket every two leading spaces as one level so
    "    Property" reads as level 2.
    """
    if not label_cell:
        return 0
    stripped = label_cell.lstrip()
    leading = len(label_cell) - len(stripped)
    return leading // 2


def _classify_row(label: str, row: list[str], indent_level: int) -> str:
    """Return one of ``"header" | "leaf" | "subtotal" | "grand_total"``."""
    if not label.strip():
        # Empty first column with values elsewhere is a continuation row,
        # treat it as a leaf so it's not mistaken for a header.
        return "leaf" if _row_has_numeric(row) else "header"

    norm = label.strip().lower()

    # Grand totals first — most specific.
    if any(norm.startswith(p) for p in _GRAND_TOTAL_PHRASES):
        return "grand_total"
    # Uppercase "TOTAL ..." at indent 0 is also a grand total signal.
    if label.strip().startswith("TOTAL ") and indent_level == 0:
        return "grand_total"

    # Subtotals — "Total ..." / "Sub-total ..." / "Sub total ...".
    if (
        norm.startswith("total ")
        or norm == "total"
        or norm.startswith("sub-total")
        or norm.startswith("sub total")
        or norm.startswith("subtotal")
    ):
        return "subtotal"

    # Headers — section labels with no numeric values.
    if not _row_has_numeric(row):
        return "header"
    if any(kw in norm for kw in _HEADER_KEYWORDS) and not _row_has_numeric(row):
        return "header"

    return "leaf"


def _parent_path(
    history: list[tuple[int, str, str]],
    indent_level: int,
) -> list[str]:
    """Walk ``history`` (oldest → newest) and collect the most recent
    ``header`` at each strictly shallower indent level.

    history entries are ``(indent_level, row_type, label)``.
    """
    path: dict[int, str] = {}
    for lvl, rtype, label in history:
        if rtype != "header":
            continue
        if lvl >= indent_level:
            continue
        path[lvl] = label
    return [path[lvl] for lvl in sorted(path)]


# ── Public API ───────────────────────────────────────────────────────────────


def tag_hierarchy(table: ExtractedTable) -> list[dict[str, Any]]:
    """Compute :pyattr:`ExtractedTable.row_meta` and return it.

    Idempotent — calling twice yields the same metadata. Mutates
    ``table.row_meta`` in place and also returns the list so callers can
    chain it into a pipeline.
    """
    meta: list[dict[str, Any]] = []
    history: list[tuple[int, str, str]] = []

    for row in table.rows:
        if not row:
            meta.append({"indent_level": 0, "row_type": "leaf", "parent_path": []})
            continue
        label_cell = row[0] if row else ""
        indent = _indent_level(label_cell)
        rtype = _classify_row(label_cell, row, indent)
        parent = _parent_path(history, indent)
        meta.append({
            "indent_level": indent,
            "row_type": rtype,
            "parent_path": parent,
        })
        history.append((indent, rtype, label_cell.strip()))

    table.row_meta = meta
    return meta
