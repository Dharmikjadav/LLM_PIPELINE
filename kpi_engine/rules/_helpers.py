"""Shared utilities for the deterministic rule extractors.

Why a private helper module
───────────────────────────
Each rule needs the same five operations: locate a row label in a
table, pull the value from the matching column, parse the value, infer
the period from the column header, and lift a verbatim source quote
from the page text. Inlining all of that in every rule would multiply
bugs and make it harder to keep the quote-verifier discipline (Step 7)
honest — the moment a rule synthesises a quote that isn't a substring
of the source, the whole quote-verifiability guarantee breaks.

Public API
──────────
* :class:`RuleContext`             — frozen carrier passed to each rule.
* :func:`build_quote`              — verbatim ±N-char slice of the page text.
* :func:`extract_pct_from_text`    — find the first ``X.X%`` figure inside a span.
* :func:`pages_for_kpi`            — pages discovered to mention a kpi_key.
* :func:`iter_table_cells_in_pages` — iterate cells of every table on those pages.
* :func:`infer_period_from_header` — uses :mod:`kpi_engine.period_parser`.
* :func:`make_kpi_row`             — construct a :class:`KPIRow` with rule defaults.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterator

from kpi_engine.models.kpi import KPIRow
from kpi_engine.normalizer import parse_value
from kpi_engine.period_parser import Period, parse_period

# ── RuleContext ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class RuleContext:
    """Frozen input bundle passed to each rule's ``extract`` function.

    Attributes:
        doc_id:           Document slug used on every emitted ``KPIRow``.
        sector:           Sector slug (``"formulations"``, ``"hospitals_healthcare"``,
                          …) — rules use this to gate region-specific
                          heuristics.
        unified_pages:    List of unified page dicts (the
                          ``output/unified/page_NNN.json`` shape).
                          Sorted by page number.
        candidates:       The Pass-A discovery candidates filtered for
                          THIS rule's kpi_key (and any of its region
                          variants for fan-out rules like geography).
        default_period:   Period to use when neither the column header
                          nor the row context discloses one.
        is_consolidated:  ``True`` / ``False`` / ``None`` — applied to
                          every emitted row when the source itself
                          doesn't say.
    """

    doc_id: str
    sector: str | None
    unified_pages: list[dict[str, Any]]
    candidates: list[dict[str, Any]]
    default_period: Period | None = None
    is_consolidated: bool | None = None

    # Pre-built page index for O(1) lookup by page number.
    _page_index: dict[int, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        idx: dict[int, dict[str, Any]] = {}
        for p in self.unified_pages:
            n = int(p.get("page") or 0)
            if n:
                idx[n] = p
        # Frozen dataclass workaround — bypass __setattr__.
        object.__setattr__(self, "_page_index", idx)

    def page(self, n: int) -> dict[str, Any] | None:
        return self._page_index.get(n)


# ── Quote helpers ────────────────────────────────────────────────────────────


def build_quote(page_text: str, span_start: int, span_end: int,
                *, max_chars: int = 200) -> str:
    """Lift a verbatim ±half-window slice of ``page_text``.

    The returned string MUST be a contiguous substring of ``page_text``
    so the Step 7 :mod:`kpi_engine.quote_verifier` can assert it
    appears verbatim in the source.

    Args:
        page_text:  The full page text we're quoting from.
        span_start: Inclusive start of the matched span.
        span_end:   Exclusive end of the matched span.
        max_chars:  Maximum total quote length. The window is centred
                    on the match; if the match itself is longer than
                    ``max_chars`` we return the match alone.
    """
    if not page_text:
        return ""
    span_start = max(0, span_start)
    span_end = min(len(page_text), max(span_start, span_end))
    width = span_end - span_start
    if width >= max_chars:
        return page_text[span_start:span_end]
    pad = (max_chars - width) // 2
    a = max(0, span_start - pad)
    b = min(len(page_text), span_end + pad)
    return page_text[a:b]


# ── Pattern matchers ─────────────────────────────────────────────────────────


_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def extract_pct_from_text(span: str) -> tuple[float, int, int] | None:
    """Return ``(value, start, end)`` of the first ``X[.Y]%`` in ``span``."""
    if not span:
        return None
    m = _PCT_RE.search(span)
    if not m:
        return None
    try:
        return float(m.group(1)), m.start(), m.end()
    except ValueError:
        return None


_NUM_TOKEN_RE = re.compile(
    r"""
    (?P<sign>[\(\-])?
    \s*
    (?P<currency>₹|`|Rs\.?|INR|US\$|\$|USD|€|EUR|£|GBP|¥|JPY)?
    \s*
    (?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)
    \s*
    (?P<mult>k|thousand|lakh[s]?|lacs?|mn|million[s]?|cr|crore[s]?|bn|billion[s]?|tn|trillion)?
    """,
    re.IGNORECASE | re.VERBOSE,
)


def find_first_number_in(span: str) -> tuple[str, int, int] | None:
    """Return the substring + span of the first parseable number in ``span``.

    Used by prose-driven rules to find "₹1,234 crore" / "12,500 employees".
    Returns ``None`` if no number-shaped substring is present.
    """
    if not span:
        return None
    m = _NUM_TOKEN_RE.search(span)
    if not m:
        return None
    return m.group(0), m.start(), m.end()


# ── Page / table iteration ───────────────────────────────────────────────────


def pages_for_kpi(candidates: list[dict[str, Any]]) -> list[int]:
    """Return the de-duplicated, sorted list of pages the KPI was found on."""
    return sorted({int(c["page"]) for c in candidates if c.get("page")})


def iter_table_cells_in_pages(
    unified_pages: list[dict[str, Any]],
    page_numbers: list[int],
) -> Iterator[tuple[int, dict[str, Any], dict[str, Any]]]:
    """Yield ``(page_num, table_dict, cell_dict)`` for every cell of every
    table on the given pages.

    Only ``table.cells`` is yielded (not raw ``rows``) because the
    cells_builder has already aligned them with headers and stripped
    formatting noise.
    """
    page_set = set(page_numbers)
    for p in unified_pages:
        n = int(p.get("page") or 0)
        if n not in page_set:
            continue
        for table in p.get("tables") or []:
            if not isinstance(table, dict):
                continue
            for cell in table.get("cells") or []:
                if isinstance(cell, dict):
                    yield n, table, cell


# ── Period helpers ───────────────────────────────────────────────────────────


def infer_period(
    column_header: str | None,
    row_label: str | None,
    page_text: str,
    default: Period | None,
) -> Period | None:
    """Walk the most-specific → least-specific signals to choose a period."""
    for src in (column_header or "", row_label or ""):
        if not src:
            continue
        p = parse_period(src)
        if p is not None:
            return p
    if default is not None:
        return default
    return parse_period(page_text)


# ── KPIRow factory ───────────────────────────────────────────────────────────


def make_kpi_row(
    *,
    ctx: RuleContext,
    page: int,
    kpi_canonical: str,
    kpi_name: str,
    category: str,
    value_raw: str,
    value: float | None,
    unit: str,
    currency: str | None,
    source_type: str,
    period: Period | None,
    context_quote: str,
    section: str | None = None,
    table_id: str | None = None,
) -> KPIRow:
    """Construct a :class:`KPIRow` with rule-layer defaults.

    Confidence is hard-coded to ``0.95`` per the plan's rule-path
    contract. ``year`` is set to the period's canonical string
    (``"FY2024"``, ``"Q3FY2024"``, …) when known, else ``None``.
    ``period_quarter`` is filled when the period type is ``QUARTER``.
    ``is_consolidated`` falls back to ``ctx.is_consolidated`` when the
    source is silent.
    """
    year = period["canonical"] if period else None
    quarter = period["quarter"] if period else None

    return KPIRow(
        doc_id=ctx.doc_id,
        page=page,
        kpi_name=kpi_name,
        kpi_canonical=kpi_canonical,
        category=category,
        value_raw=value_raw,
        value=value,
        unit=unit,
        currency=currency,
        source_type=source_type,
        confidence=0.95,
        year=year,
        section=section,
        context=context_quote,
        table_id=table_id,
        period_quarter=quarter,
        is_consolidated=ctx.is_consolidated,
        # Step 7 sector-aware fields. Rule rows always carry path="rule"
        # and an exact_quote that mirrors the context (the rule
        # discipline forces context to be a verbatim source slice — see
        # build_quote() above). The verifier in
        # kpi_engine.quote_verifier.verify_row will re-check this against
        # the page source as the row flows through the runner.
        exact_quote=context_quote,
        path="rule",
        review_status="pending",
        warnings=[],
    )


# ── Numeric parsing facade ──────────────────────────────────────────────────


def parse_cell_value(raw: str | None) -> tuple[float | None, str, str | None]:
    """Thin facade over :func:`kpi_engine.normalizer.parse_value` so rule
    modules don't need to import the normalizer directly. Keeps the
    rules self-documenting about what they're parsing."""
    return parse_value(raw)


# ── Misc ─────────────────────────────────────────────────────────────────────


def lower_strip(s: str | None) -> str:
    """Lower-cased, whitespace-collapsed view used for substring tests."""
    if not s:
        return ""
    return " ".join(str(s).split()).lower()


def matches_any(target: str | None, needles: list[str]) -> bool:
    """Case-insensitive substring test across a list of phrases."""
    t = lower_strip(target)
    if not t:
        return False
    return any(n.lower() in t for n in needles if n)
