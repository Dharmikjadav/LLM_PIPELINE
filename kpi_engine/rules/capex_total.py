"""Rule: ``capex_total`` — total capital expenditure for the period.

Two extraction paths
────────────────────
1. **Cash-flow / notes table** — the most authoritative source. We look
   for a row whose label is a strong capex synonym
   ("capital expenditure", "additions to property, plant and equipment",
   "additions to PP&E and capital work-in-progress") and read the
   value from the column whose header parses as a fiscal period.

2. **Prose** — a fallback for ARs that summarise capex in the chairman's
   letter or MD&A ("Capital expenditure during the year was ₹1,234 crore").

Confidence
──────────
Both paths ship at ``0.95``. The validator (Step 8) will downrank
values that are wildly out of band.
"""

from __future__ import annotations

import re

from kpi_engine.models.kpi import KPIRow
from kpi_engine.rules._helpers import (
    RuleContext,
    build_quote,
    find_first_number_in,
    infer_period,
    iter_table_cells_in_pages,
    lower_strip,
    make_kpi_row,
    pages_for_kpi,
    parse_cell_value,
)

# Row-label phrases (lower-cased) that almost always denote total capex.
_TABLE_LABELS = (
    "additions to property, plant and equipment",
    "additions to property plant and equipment",
    "additions to ppe",
    "additions to ppe and capital work-in-progress",
    "purchase of property, plant and equipment",
    "purchase of property plant and equipment",
    "capital expenditure",
    "capex",
)

# Prose triggers — precede a money figure.
_PROSE_PATTERNS = (
    re.compile(
        r"capital\s+expenditure[^\n]*?(?:was|stood\s+at|amounted\s+to|of)?[^\n\d]*"
        r"(?P<num>[₹`Rs.\$]*\s*\d[\d,\.]*\s*"
        r"(?:k|thousand|lakh[s]?|lacs?|mn|million[s]?|cr|crore[s]?|bn|billion[s]?))",
        re.IGNORECASE,
    ),
    re.compile(
        r"capex[^\n]*?(?:was|stood\s+at|amounted\s+to|of)?[^\n\d]*"
        r"(?P<num>[₹`Rs.\$]*\s*\d[\d,\.]*\s*"
        r"(?:k|thousand|lakh[s]?|lacs?|mn|million[s]?|cr|crore[s]?|bn|billion[s]?))",
        re.IGNORECASE,
    ),
)


_KPI_NAME = "Capital expenditure (total)"
_CATEGORY = "investment"


def extract(ctx: RuleContext) -> list[KPIRow]:
    out: list[KPIRow] = []
    seen: set[tuple[int, str]] = set()  # (page, period_canonical)

    pages = pages_for_kpi(ctx.candidates)

    # ── Path 1: table rows ─────────────────────────────────────────────────
    for page_num, table, cell in iter_table_cells_in_pages(ctx.unified_pages, pages):
        row_label = lower_strip(cell.get("row_label"))
        if not any(lbl in row_label for lbl in _TABLE_LABELS):
            continue

        col_header = str(cell.get("column_header") or "")
        page_text = str((ctx.page(page_num) or {}).get("text") or "")
        period = infer_period(col_header, str(cell.get("row_label") or ""),
                              page_text, ctx.default_period)

        value_raw = str(cell.get("value") or "").strip()
        if not value_raw:
            continue
        value, unit, currency = parse_cell_value(value_raw)
        if value is None:
            continue
        # Ignore percentage-type cells (e.g. "% of sales" columns).
        if unit == "percent":
            continue

        period_can = period["canonical"] if period else "default"
        key = (page_num, period_can)
        if key in seen:
            continue
        seen.add(key)

        # Build a verbatim quote from the page text. If the label is
        # present in the page text, use that span; otherwise fall back
        # to the table title.
        quote = _table_quote(page_text, cell, table)

        out.append(make_kpi_row(
            ctx=ctx,
            page=page_num,
            kpi_canonical="capex_total",
            kpi_name=_KPI_NAME,
            category=_CATEGORY,
            value_raw=value_raw,
            value=value,
            unit=unit,
            currency=currency,
            source_type="table",
            period=period,
            context_quote=quote,
            section=str(table.get("title") or "") or None,
            table_id=str(table.get("table_id") or "") or None,
        ))

    # ── Path 2: prose ──────────────────────────────────────────────────────
    for page_num in pages:
        page = ctx.page(page_num)
        if not page:
            continue
        text = str(page.get("text") or "")
        if not text:
            continue
        for pat in _PROSE_PATTERNS:
            for m in pat.finditer(text):
                num_str = m.group("num")
                value, unit, currency = parse_cell_value(num_str)
                if value is None or unit == "percent":
                    continue
                period = infer_period(
                    column_header=None, row_label=None,
                    page_text=text[max(0, m.start() - 200):m.end() + 200],
                    default=ctx.default_period,
                )
                period_can = period["canonical"] if period else "default"
                key = (page_num, period_can)
                if key in seen:
                    continue
                seen.add(key)
                quote = build_quote(text, m.start(), m.end(), max_chars=200)
                out.append(make_kpi_row(
                    ctx=ctx,
                    page=page_num,
                    kpi_canonical="capex_total",
                    kpi_name=_KPI_NAME,
                    category=_CATEGORY,
                    value_raw=num_str.strip(),
                    value=value,
                    unit=unit,
                    currency=currency,
                    source_type="prose",
                    period=period,
                    context_quote=quote,
                ))
    return out


def _table_quote(page_text: str, cell: dict, table: dict) -> str:
    """Find a verbatim slice that contains the row label, falling back to
    the table title if the label isn't present in the flat text."""
    if not page_text:
        return ""
    needle = (cell.get("row_label") or "").strip()
    if needle and needle in page_text:
        idx = page_text.index(needle)
        return build_quote(page_text, idx, idx + len(needle), max_chars=200)
    title = (table.get("title") or "").strip()
    if title and title in page_text:
        idx = page_text.index(title)
        return build_quote(page_text, idx, idx + len(title), max_chars=200)
    # Last resort: empty quote — Step 7's quote_verifier will fail this
    # row and Step 9's promotion gate will keep it pending until a human
    # reviews it.
    return ""
