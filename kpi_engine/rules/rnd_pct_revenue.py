"""Rule: ``rnd_pct_revenue`` — R&D as % of revenue.

Two extraction paths
────────────────────
1. **Prose** — the most reliable form in Indian biopharma ARs because
   the figure is explicitly stated. Pattern::

       R&D as % of revenue stood at 7.5% during FY24
       Research and development expenditure was 6.8% of revenue

   The rule lifts the percentage and ties it to the period inside the
   surrounding sentence (or the document's default period).

2. **Computed** — when the prose form isn't present but both
   ``rnd_total`` and ``revenue_total`` candidates were discovered on
   the same page, we look up the table values and divide. (Deferred
   to a later step — Pass B's LLM fallback handles the multi-row
   compute case better than a hand-coded join.)

Confidence
──────────
Prose-extracted rows ship at the rule-layer default of ``0.95``.
"""

from __future__ import annotations

import re

from kpi_engine.models.kpi import KPIRow
from kpi_engine.period_parser import parse_periods
from kpi_engine.rules._helpers import (
    RuleContext,
    build_quote,
    extract_pct_from_text,
    infer_period,
    lower_strip,
    make_kpi_row,
    pages_for_kpi,
)


# Surface forms that a sentence-level prose hit *must* contain. We check
# membership against the lower-cased page text within a 240-char window
# centred on the percent figure, so trailing punctuation / commas are
# fine.
_PROSE_TRIGGERS = (
    "r&d as % of revenue",
    "r&d as percentage of revenue",
    "r&d / revenue",
    "research and development as a percentage of revenue",
    "r&d spend as % of sales",
    "research and development expenditure was",
    "research and development expense was",
)

_KPI_NAME = "R&D as % of revenue"
_CATEGORY = "r_and_d"
_WINDOW = 200  # ± half-window around the percent figure


def extract(ctx: RuleContext) -> list[KPIRow]:
    out: list[KPIRow] = []
    seen: set[tuple[int, str]] = set()  # (page, period_canonical)

    for page_num in pages_for_kpi(ctx.candidates):
        page = ctx.page(page_num)
        if not page:
            continue
        text = str(page.get("text") or "")
        if not text:
            continue

        lt = text.lower()
        # Pre-compute every period mention on the page so we can attribute
        # each percent figure to the *nearest* period (by character offset)
        # — not just the textually-earliest one. Without this, a sentence
        # like "7.5% in FY24, up from 6.8% in FY23" would tag both
        # percents with FY24 because parse_period returns the first match.
        page_periods = parse_periods(text)

        # Find every percent figure in the page; for each one, check
        # whether the surrounding window contains a trigger phrase.
        for m in re.finditer(r"\d+(?:\.\d+)?\s*%", text):
            a = max(0, m.start() - _WINDOW)
            b = min(len(text), m.end() + _WINDOW)
            window_lower = lt[a:b]
            if not any(t in window_lower for t in _PROSE_TRIGGERS):
                continue
            pct_hit = extract_pct_from_text(text[m.start():m.end() + 1])
            if not pct_hit:
                continue
            value, _ps, _pe = pct_hit
            # Sanity bounds: R&D / revenue is typically 0–25% in pharma.
            # Drop figures outside (0, 100] which mostly catches dates,
            # ratios, and OCR noise.
            if not (0 < value <= 100):
                continue

            # Period — pick the closest one by char distance, falling back
            # to the document default and finally to ``None``.
            period = _nearest_period(page_periods, m.start(), m.end(),
                                     text=text)
            if period is None:
                period = ctx.default_period
            period_can = period["canonical"] if period else "default"
            key = (page_num, period_can)
            if key in seen:
                continue
            seen.add(key)

            quote = build_quote(text, m.start(), m.end(), max_chars=200)
            value_raw = m.group(0)
            out.append(make_kpi_row(
                ctx=ctx,
                page=page_num,
                kpi_canonical="rnd_pct_revenue",
                kpi_name=_KPI_NAME,
                category=_CATEGORY,
                value_raw=value_raw,
                value=value,
                unit="percent",
                currency=None,
                source_type="prose",
                period=period,
                context_quote=quote,
                section=_first_heading(page),
            ))
    return out


def _nearest_period(periods, span_start: int, span_end: int, *, text: str):
    """Pick the period whose source substring is closest to the percent.

    ``parse_periods`` returns periods in textual order; we have to
    re-locate each in the page text to compute a distance. Returns
    ``None`` if no periods were found on the page.
    """
    if not periods:
        return None
    centre = (span_start + span_end) // 2
    best = None
    best_dist = 10**9
    for p in periods:
        src = p.get("source") or ""
        if not src:
            continue
        idx = text.find(src)
        if idx < 0:
            continue
        period_centre = idx + len(src) // 2
        dist = abs(period_centre - centre)
        if dist < best_dist:
            best_dist = dist
            best = p
    return best


def _first_heading(page: dict) -> str | None:
    """Pick the first heading on the page as a section hint, if any."""
    h = page.get("headings")
    if isinstance(h, list) and h:
        first = h[0]
        if isinstance(first, str) and first.strip():
            return first.strip()
    return None
