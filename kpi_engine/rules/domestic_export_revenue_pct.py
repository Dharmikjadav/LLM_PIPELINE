"""Rule: ``domestic_export_revenue_pct`` — share of revenue by geography.

Strategy
────────
Find a geographic-revenue-shaped table with two recognisable rows:

    Domestic / India     A
    Exports / Overseas   B

Compute ``A / (A + B) * 100`` and ``B / (A + B) * 100``. Emit two
``KPIRow`` objects, one for the domestic share and one for the export
share, both under the same ``kpi_canonical = "domestic_export_revenue_pct"``
but with ``kpi_name`` distinguishing the half (``"Domestic share"`` /
``"Export share"``).

The rule prefers numeric magnitudes over published percent columns
because mixed-unit tables in Indian ARs sometimes report both — using
the magnitudes guarantees the two halves sum to ~100 (the validator
in Step 8 will then assert that explicitly).

Confidence
──────────
Both halves ship at the rule-layer default of ``0.95``.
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


_GEOGRAPHIC_TABLE_KEYWORDS = (
    "geographic", "geography", "regional", "by region",
    "revenue by geography", "business mix", "segment",
    "domestic and export", "domestic vs export",
)

_DOMESTIC_LABELS = ("domestic", "india ", "india formulations")
_EXPORT_LABELS = ("export", "overseas", "international", "outside india")

_KPI_CANONICAL = "domestic_export_revenue_pct"
_CATEGORY = "geographic_revenue"


def extract(ctx: RuleContext) -> list[KPIRow]:
    out: list[KPIRow] = []
    # Group cells per (page, table_id, period_canonical) so we pair the
    # domestic + export halves from the same time bucket.
    groups: dict[tuple[int, str, str], dict[str, dict]] = {}

    pages = pages_for_kpi(ctx.candidates)
    for page_num, table, cell in iter_table_cells_in_pages(ctx.unified_pages, pages):
        title = lower_strip(table.get("title"))
        headers_blob = lower_strip(" ".join(map(str, table.get("headers") or [])))
        if not any(kw in title + " " + headers_blob for kw in _GEOGRAPHIC_TABLE_KEYWORDS):
            continue

        rl = lower_strip(cell.get("row_label"))
        if not rl:
            continue
        bucket_label: str | None = None
        if any(n in rl for n in _DOMESTIC_LABELS):
            bucket_label = "domestic"
        elif any(n in rl for n in _EXPORT_LABELS):
            bucket_label = "export"
        if bucket_label is None:
            continue

        value_raw = str(cell.get("value") or "").strip()
        value, unit, currency = parse_cell_value(value_raw)
        if value is None:
            continue
        # Use the magnitude column. Skip explicit percent columns.
        if unit == "percent":
            continue

        page_text = str((ctx.page(page_num) or {}).get("text") or "")
        period = infer_period(
            cell.get("column_header"), cell.get("row_label"),
            page_text, ctx.default_period,
        )
        period_can = period["canonical"] if period else "default"
        gkey = (page_num, str(table.get("table_id") or ""), period_can)

        groups.setdefault(gkey, {})
        # If both labels appear (some ARs publish "Total domestic" and
        # "Domestic" subtotal), prefer the *larger* magnitude as the
        # roll-up.
        prev = groups[gkey].get(bucket_label)
        if prev is None or value > (prev.get("value") or 0):
            groups[gkey][bucket_label] = {
                "value": value,
                "value_raw": value_raw,
                "unit": unit,
                "currency": currency,
                "cell": cell,
                "table": table,
                "page_text": page_text,
                "period": period,
            }

    # ── Compute halves ────────────────────────────────────────────────────
    for (page_num, _table_id, _period_can), pair in groups.items():
        if "domestic" not in pair or "export" not in pair:
            continue
        d = pair["domestic"]
        e = pair["export"]
        total = d["value"] + e["value"]
        if total <= 0:
            continue
        d_pct = round(d["value"] / total * 100, 4)
        e_pct = round(e["value"] / total * 100, 4)

        for half_name, half_pct, src in (
            ("Domestic share", d_pct, d),
            ("Export share",   e_pct, e),
        ):
            out.append(make_kpi_row(
                ctx=ctx,
                page=page_num,
                kpi_canonical=_KPI_CANONICAL,
                kpi_name=half_name,
                category=_CATEGORY,
                value_raw=f"{half_pct}%",
                value=half_pct,
                unit="percent",
                currency=None,
                source_type="computed",
                period=src["period"],
                context_quote=_quote_for(src["page_text"], src["cell"], src["table"]),
                section=str(src["table"].get("title") or "") or None,
                table_id=str(src["table"].get("table_id") or "") or None,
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
