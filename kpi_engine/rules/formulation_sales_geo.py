"""Rule: ``formulation_sales_geo`` — geographic split of formulation sales.

Fans out into five potential KPIs from one logical extractor::

    formulation_sales_total
    formulation_sales_domestic
    formulation_sales_us
    formulation_sales_emerging_markets
    formulation_sales_rest_of_world

Strategy
────────
Look for a table whose title or headers mark it as a geography /
segment split (``"Geographic"`` / ``"Regional revenue"`` /
``"Business mix"`` / ``"Revenue by geography"``) and whose row labels
include any of the standard region names. For each region row we emit
one KPI row using the value in the most-recent-period column.

Only emits a row when the table is sector-appropriate (the rule is
gated to formulations / api_bulk_drug). Hospitals, biotech, etc. do not
fan into formulation_sales_<region>.

Confidence
──────────
Rows ship at the rule-layer default of ``0.95``.
"""

from __future__ import annotations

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


# Map (region_label_substring) → (kpi_key, kpi_name).
_REGION_MAP: list[tuple[tuple[str, ...], str, str]] = [
    (
        ("united states", "us business", "north america", "us "),
        "formulation_sales_us",
        "US formulation sales",
    ),
    (
        ("emerging market",),
        "formulation_sales_emerging_markets",
        "Emerging markets formulation sales",
    ),
    (
        ("rest of the world", "rest of world", "row "),
        "formulation_sales_rest_of_world",
        "Rest of world formulation sales",
    ),
    (
        ("india ", "india formulations", "domestic formulations",
         "domestic business", "domestic"),
        "formulation_sales_domestic",
        "Domestic formulation sales (India)",
    ),
    (
        ("total formulation", "formulation revenue", "total formulations"),
        "formulation_sales_total",
        "Formulation sales (total)",
    ),
]

_GEOGRAPHIC_TABLE_KEYWORDS = (
    "geographic", "geography", "regional", "by region",
    "revenue by geography", "business mix", "segment", "regional revenue",
)

_SECTORS_ALLOWED = {"formulations", "api_bulk_drug"}
_CATEGORY = "geographic_revenue"


def extract(ctx: RuleContext) -> list[KPIRow]:
    if ctx.sector and ctx.sector not in _SECTORS_ALLOWED:
        return []
    out: list[KPIRow] = []
    seen: set[tuple[int, str, str]] = set()  # (page, kpi_key, period_can)

    pages = pages_for_kpi(ctx.candidates)

    for page_num, table, cell in iter_table_cells_in_pages(ctx.unified_pages, pages):
        # Must be a geographic-revenue-shaped table.
        title = lower_strip(table.get("title"))
        headers_blob = lower_strip(" ".join(map(str, table.get("headers") or [])))
        gating = title + " " + headers_blob
        if not any(kw in gating for kw in _GEOGRAPHIC_TABLE_KEYWORDS):
            continue

        rl = lower_strip(cell.get("row_label"))
        if not rl:
            continue

        kpi_key = None
        kpi_name = None
        for needles, k_key, k_name in _REGION_MAP:
            if any(n in rl for n in needles):
                kpi_key, kpi_name = k_key, k_name
                break
        if not kpi_key:
            continue

        value_raw = str(cell.get("value") or "").strip()
        if not value_raw:
            continue
        value, unit, currency = parse_cell_value(value_raw)
        if value is None:
            continue
        # Skip percent columns — those are mix %, not revenue value.
        if unit == "percent":
            continue

        page_text = str((ctx.page(page_num) or {}).get("text") or "")
        period = infer_period(
            cell.get("column_header"), cell.get("row_label"),
            page_text, ctx.default_period,
        )
        period_can = period["canonical"] if period else "default"
        key = (page_num, kpi_key, period_can)
        if key in seen:
            continue
        seen.add(key)

        quote = _quote_for(page_text, cell, table)
        out.append(make_kpi_row(
            ctx=ctx,
            page=page_num,
            kpi_canonical=kpi_key,
            kpi_name=kpi_name or kpi_key,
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
