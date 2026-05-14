"""Deterministic ``kpi_lookup`` intent router.

Detects "what is <KPI> for <PERIOD>" patterns without involving the LLM.
A successful match short-circuits the QA layer to look up
``kpis_published.json`` directly — no evidence assembly, no LLM call.

How it works
────────────
1. Scan the query for any alias / synonym / label registered in
   ``config/kpi_templates/``. Longest-match wins so
   ``"R&D as % of revenue"`` is preferred over the bare ``"R&D"``
   substring of itself.

2. Scan the query for a period mention via
   :func:`kpi_engine.period_parser.parse_period`. If the user wrote
   "for FY24" / "in FY 2022-23" / "as on March 31, 2024", we can pin
   the answer to a single time bucket.

3. Compute a confidence score:
       * 1.00  — alias hit + period hit
       * 0.70  — alias hit, no period
       * 0.00  — no alias hit (router declines)

Threshold for short-circuiting is left to the caller — the router
returns the match as-is and lets :class:`query_engine.engine.QueryEngine`
decide whether to override the LLM intent.

Public API
──────────
* :func:`detect`  — examines one query and returns a :class:`KpiLookupMatch`
                    or ``None`` on no-hit.
"""

from __future__ import annotations

from dataclasses import dataclass

from kpi_engine.period_parser import Period, parse_period
from lib.kpi_templates import JsonKpiTemplateStore, KpiTemplate

# ── Match container ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class KpiLookupMatch:
    """Result of a successful router match."""

    kpi_canonical: str
    kpi_label: str
    matched_term: str
    sector: str             # Sector slug of the matched template entry.
    period: Period | None   # ``None`` when the query didn't mention one.
    confidence: float


# ── Module-level cache ──────────────────────────────────────────────────────

_TEMPLATE_INDEX: list[tuple[str, str, KpiTemplate]] | None = None


def _build_index() -> list[tuple[str, str, KpiTemplate]]:
    """Flatten every (label / alias / synonym, lowered) → template into one
    list, sorted by needle length descending so the longest match wins."""
    store = JsonKpiTemplateStore()
    out: list[tuple[str, str, KpiTemplate]] = []
    seen: set[tuple[str, str]] = set()  # (kpi_key, lowered_term) — dedupe
    for tpl in store.all():
        terms: list[str] = []
        if tpl.label:
            terms.append(tpl.label)
        terms.extend(tpl.aliases or [])
        terms.extend(tpl.synonyms or [])
        for term in terms:
            t = term.strip()
            if len(t) < 3:
                continue
            key = (tpl.kpi_key, t.lower())
            if key in seen:
                continue
            seen.add(key)
            out.append((t, t.lower(), tpl))
    out.sort(key=lambda x: (-len(x[1]), x[0]))
    return out


def _get_index() -> list[tuple[str, str, KpiTemplate]]:
    global _TEMPLATE_INDEX
    if _TEMPLATE_INDEX is None:
        _TEMPLATE_INDEX = _build_index()
    return _TEMPLATE_INDEX


def reload_templates() -> None:
    """Drop the cached template index — call after editing template JSON
    in a long-running process."""
    global _TEMPLATE_INDEX
    _TEMPLATE_INDEX = None


# ── Question-shape gate ─────────────────────────────────────────────────────

# Only fire on queries that *look* like KPI questions. Avoids hijacking
# definitional / explanatory queries that happen to mention a KPI alias.
_KPI_QUESTION_TOKENS = (
    "what is", "what was", "what's", "whats",
    "show me", "give me", "tell me",
    "value of", "number of", "how many", "how much",
    "report", "for fy", "for the year",
)


def _looks_like_kpi_question(query: str) -> bool:
    q = query.lower()
    if any(tok in q for tok in _KPI_QUESTION_TOKENS):
        return True
    # ``X in FY24`` / ``X for FY24`` is a common short form.
    return any(piece in q for piece in (" for fy", " in fy", " in cy", " for cy"))


# ── Public API ──────────────────────────────────────────────────────────────


def detect(query: str) -> KpiLookupMatch | None:
    """Examine ``query`` and return a :class:`KpiLookupMatch` or ``None``.

    Args:
        query: Raw user query (any casing / whitespace).
    """
    if not query or not query.strip():
        return None

    q_lower = " ".join(query.lower().split())

    # Period detection first — cheap and lets us early-out when the
    # match is borderline.
    period = parse_period(query)

    # Alias scan. Longest-first so "R&D as % of revenue" beats "R&D".
    matched: tuple[str, KpiTemplate] | None = None
    for term_orig, term_low, tpl in _get_index():
        if term_low in q_lower:
            matched = (term_orig, tpl)
            break

    if matched is None:
        return None

    matched_term, tpl = matched

    # Question-shape gate: a bare mention of a KPI alias inside a
    # narrative query like "tell me about R&D" should NOT short-circuit
    # the regular QA flow. Require either a KPI question phrase OR a
    # period mention.
    if not _looks_like_kpi_question(query) and period is None:
        return None

    confidence = 1.0 if period is not None else 0.7
    return KpiLookupMatch(
        kpi_canonical=tpl.kpi_key,
        kpi_label=tpl.label,
        matched_term=matched_term,
        sector=tpl.sector,
        period=period,
        confidence=confidence,
    )
