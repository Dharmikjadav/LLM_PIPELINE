"""Rule: ``arpob`` — average revenue per occupied bed (hospitals only).

Strategy
────────
Two paths, one gating constraint.

* **Gating** — only fires when ``ctx.sector == "hospitals_healthcare"``
  (or ``None``, in which case we still allow it because the discovery
  fallback couldn't pick a sector).

* **Prose** — almost universal in hospital ARs::

      ARPOB during the year was Rs. 58,000 per occupied bed
      ARPOB stood at ₹62,500
      Average revenue per occupied bed (ARPOB) of ₹55,000

* **Table** — operational metrics dashboards carry an ARPOB row.

Confidence
──────────
Both paths ship at the rule-layer default of ``0.95``. The validator
(Step 8) will sanity-check the magnitude (Indian hospitals run roughly
₹30,000 – ₹150,000 ARPOB).
"""

from __future__ import annotations

import re

from kpi_engine.models.kpi import KPIRow
from kpi_engine.rules._helpers import (
    RuleContext,
    build_quote,
    infer_period,
    iter_table_cells_in_pages,
    lower_strip,
    make_kpi_row,
    pages_for_kpi,
    parse_cell_value,
)


_KPI_NAME = "ARPOB (average revenue per occupied bed)"
_CATEGORY = "operational"
_SECTORS_ALLOWED = {"hospitals_healthcare", None}

_TABLE_LABELS = (
    "arpob",
    "average revenue per occupied bed",
    "revenue per occupied bed",
)

_PROSE_PATTERNS = (
    re.compile(
        r"\barpob\b[^\n]*?"
        r"(?P<num>[₹`Rs.\$]*\s*\d[\d,]*(?:\.\d+)?\s*"
        r"(?:k|thousand|lakh[s]?|lacs?|mn|million[s]?|cr|crore[s]?)?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"average\s+revenue\s+per\s+occupied\s+bed[^\n]*?"
        r"(?P<num>[₹`Rs.\$]*\s*\d[\d,]*(?:\.\d+)?\s*"
        r"(?:k|thousand|lakh[s]?|lacs?|mn|million[s]?|cr|crore[s]?)?)",
        re.IGNORECASE,
    ),
)


def extract(ctx: RuleContext) -> list[KPIRow]:
    if ctx.sector not in _SECTORS_ALLOWED:
        return []
    out: list[KPIRow] = []
    seen: set[tuple[int, str]] = set()

    pages = pages_for_kpi(ctx.candidates)

    # ── Path 1: table cells ───────────────────────────────────────────────
    for page_num, table, cell in iter_table_cells_in_pages(ctx.unified_pages, pages):
        rl = lower_strip(cell.get("row_label"))
        if not any(lbl in rl for lbl in _TABLE_LABELS):
            continue
        value_raw = str(cell.get("value") or "").strip()
        if not value_raw:
            continue
        value, unit, currency = parse_cell_value(value_raw)
        if value is None or unit == "percent":
            continue
        # Sanity bound — Indian hospitals: roughly 30,000 – 150,000 ARPOB.
        if not (1_000 <= value <= 5_000_000):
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
        out.append(make_kpi_row(
            ctx=ctx,
            page=page_num,
            kpi_canonical="arpob",
            kpi_name=_KPI_NAME,
            category=_CATEGORY,
            value_raw=value_raw,
            value=value,
            unit=unit,
            currency=currency,
            source_type="table",
            period=period,
            context_quote=_quote_for(page_text, cell, table),
            section=str(table.get("title") or "") or None,
            table_id=str(table.get("table_id") or "") or None,
        ))

    # ── Path 2: prose ────────────────────────────────────────────────────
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
                if not (1_000 <= value <= 5_000_000):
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
                    kpi_canonical="arpob",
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
