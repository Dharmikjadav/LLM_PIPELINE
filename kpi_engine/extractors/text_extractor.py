"""Pull KPIs out of body text using catalog-declared regex patterns.

Each ``KPIDefinition`` may carry one or more ``prose_patterns`` — each must
have a single capturing group around the numeric value. We scan the page's
``raw_text`` for every pattern and emit a KPIRow per match.

Year is sourced from ±200 chars around the hit (configurable via
``config.CONTEXT_WINDOW_CHARS``). Confidence is higher when a year is
found near the value than when it isn't.
"""

from __future__ import annotations

from typing import Any

from kpi_engine import config
from kpi_engine.catalog import all_definitions
from kpi_engine.models.kpi import KPIRow
from kpi_engine.normalizer import (
    parse_consolidation,
    parse_quarter,
    parse_value,
    parse_year,
)


def _surrounding(text: str, span: tuple[int, int], pad: int) -> str:
    a, b = span
    return text[max(0, a - pad): min(len(text), b + pad)].strip()


def extract_from_text(
    page_text: str | None,
    doc_id:    str,
    page:      int,
    section:   str | None = None,
) -> list[KPIRow]:
    """Run every catalog prose pattern over ``page_text`` and collect hits."""
    if not page_text:
        return []
    rows: list[KPIRow] = []

    for defn in all_definitions():
        for pat in defn.compiled_prose():
            for m in pat.finditer(page_text):
                value_str = m.group(1)
                # The captured token might be just a number — re-parse the
                # entire match span so the unit (crore/million) is picked up.
                whole = m.group(0)
                val, unit, currency = parse_value(whole)
                if val is None and value_str:
                    val, unit, currency = parse_value(value_str)
                if val is None:
                    continue

                # Force the value-shape declared by the catalog when the
                # parser can't tell. e.g. EBITDA-margin patterns end in `%`
                # but the numeric core might be parsed as plain.
                if defn.value_shape == "percent" and unit == "number":
                    unit = "percent"

                ctx = _surrounding(page_text, m.span(),
                                   pad=config.CONTEXT_WINDOW_CHARS)
                year = parse_year(ctx)
                quarter = parse_quarter(ctx)
                # Section heading is the most reliable consolidation
                # signal in prose; the surrounding ±200 chars rarely
                # mention it explicitly. Fall back to the context anyway.
                consolidated = parse_consolidation(section, ctx)
                conf = (config.PROSE_WITH_YEAR_CONFIDENCE if year
                        else config.PROSE_NO_YEAR_CONFIDENCE)

                rows.append(KPIRow(
                    doc_id=doc_id,
                    page=page,
                    kpi_name=defn.canonical.replace("_", " ").title(),
                    kpi_canonical=defn.canonical,
                    category=defn.category,
                    value_raw=whole.strip()[:120],
                    value=val,
                    unit=unit,
                    currency=currency,
                    year=year,
                    period_quarter=quarter,
                    is_consolidated=consolidated,
                    section=section,
                    context=ctx[:400],
                    source_type="prose",
                    table_id=None,
                    confidence=conf,
                ))

    return rows
