"""Rule: ``total_employees`` — total permanent employees / headcount.

Two extraction paths
────────────────────
1. **Prose** — the BRSR section + chairman's letter both stamp the
   number explicitly::

       The Company employs 38,400 people across 100 countries.
       Total permanent employees as on 31 March 2024 stood at 36,212.
       Headcount: 12,500.

2. **Table** — BRSR Principle 5 disclosure tables use a row labelled
   "Permanent employees" (or "Total employees") with a numeric total
   row.

Confidence
──────────
Both paths ship at ``0.95``. The validator (Step 8) will sanity-check
the magnitude (no Indian biopharma firm employs less than 100 or more
than 200,000).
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


_TABLE_LABELS = (
    "permanent employees",
    "total permanent employees",
    "total employees",
    "number of permanent employees",
    "permanent workers",      # included as fallback for joint disclosures
)

_PROSE_PATTERNS = (
    re.compile(
        r"(?:total\s+)?(?:permanent\s+)?employees?\s+"
        r"(?:as\s+(?:on|at)[^\n]*?)?"
        r"(?:stood\s+at|was|is|of|—|:|are)\s*"
        r"(?P<num>\d[\d,]*)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:headcount|workforce|people\s+strength)\s*[:\-]?\s*"
        r"(?P<num>\d[\d,]*)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:employs|employed)\s+(?P<num>\d[\d,]*)\s+(?:people|persons|employees)",
        re.IGNORECASE,
    ),
)


_KPI_NAME = "Total employees"
_CATEGORY = "human_capital"


def extract(ctx: RuleContext) -> list[KPIRow]:
    out: list[KPIRow] = []
    seen: set[tuple[int, str]] = set()

    pages = pages_for_kpi(ctx.candidates)

    # ── Path 1: table ──────────────────────────────────────────────────────
    for page_num, table, cell in iter_table_cells_in_pages(ctx.unified_pages, pages):
        rl = lower_strip(cell.get("row_label"))
        if not rl:
            continue
        # Require an exact-ish hit — partial substrings like "permanent" alone
        # would catch unrelated rows.
        if not any(rl == lbl or rl == "total " + lbl for lbl in _TABLE_LABELS):
            continue
        # Filter to "Total" column when the table breaks employees down by
        # gender / location. If a "Total" column is present we use it;
        # otherwise we accept any numeric column.
        col_header = lower_strip(cell.get("column_header"))
        if col_header and "total" not in col_header and col_header not in {
            "permanent employees", "permanent workers", "permanent",
        } and not _looks_like_period_header(col_header):
            continue

        value_raw = str(cell.get("value") or "").strip()
        if not value_raw:
            continue
        value, unit, currency = parse_cell_value(value_raw)
        if value is None:
            continue
        # Headcount is integer-magnitude; reject percentages and currency.
        if unit in ("percent",):
            continue
        # 100 .. 500_000 sanity bound.
        if not (100 <= value <= 500_000):
            continue

        period = infer_period(
            cell.get("column_header"), cell.get("row_label"),
            str((ctx.page(page_num) or {}).get("text") or ""),
            ctx.default_period,
        )
        period_can = period["canonical"] if period else "default"
        key = (page_num, period_can)
        if key in seen:
            continue
        seen.add(key)

        page_text = str((ctx.page(page_num) or {}).get("text") or "")
        quote = _quote_for(page_text, cell, table)
        out.append(make_kpi_row(
            ctx=ctx,
            page=page_num,
            kpi_canonical="total_employees",
            kpi_name=_KPI_NAME,
            category=_CATEGORY,
            value_raw=value_raw,
            value=value,
            unit="count",
            currency=None,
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
                raw = m.group("num")
                value, _, _ = parse_cell_value(raw)
                if value is None:
                    continue
                if not (100 <= value <= 500_000):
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
                    kpi_canonical="total_employees",
                    kpi_name=_KPI_NAME,
                    category=_CATEGORY,
                    value_raw=raw,
                    value=value,
                    unit="count",
                    currency=None,
                    source_type="prose",
                    period=period,
                    context_quote=quote,
                ))
    return out


def _quote_for(page_text: str, cell: dict, table: dict) -> str:
    needle = (cell.get("row_label") or "").strip()
    if needle and needle in page_text:
        idx = page_text.index(needle)
        return build_quote(page_text, idx, idx + len(needle), max_chars=200)
    title = (table.get("title") or "").strip()
    if title and title in page_text:
        idx = page_text.index(title)
        return build_quote(page_text, idx, idx + len(title), max_chars=200)
    return ""


def _looks_like_period_header(s: str) -> bool:
    """Quick check: column headers containing FY/Year/Date are valid period
    columns and we DON'T require a 'Total' label there."""
    if not s:
        return False
    s = s.lower()
    return any(tok in s for tok in ("fy", "year", "31 march", "march 31",
                                    "march, 31", "31st march"))
