"""
Query router — classify queries and dispatch to specialised retrieval paths.

Why
───
Different question types are answered most accurately by different retrieval
strategies. ``"What is the CIN?"`` is a metadata lookup. ``"Q4 revenue
growth?"`` wants tables. ``"What's on the donut chart on page 22?"`` wants
the vision summary. Treating all of them with one generic tree-search wastes
LLM calls and often picks the wrong evidence.

This module sits between ``query_engine`` (intent extraction) and
``tree_search`` / ``qa_engine``. Given a ``QueryIntent``, it returns a
``RouteDecision`` that callers honour.

Routes
──────
  metadata        → direct lookup, no LLM
  table_first     → bias context budget toward tables (50%→70%)
  chart_first     → bias context budget toward chart summaries (25%→55%)
  comparison      → multi-document / multi-section retrieval
  default         → standard tree-search + page-scanner + qa_engine
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field as dc_field
from typing import Any

from lib.finance_aliases import (
    CHART_KEYWORDS as _CHART_KEYWORDS,
    KPI_KEYWORDS as _KPI_KEYWORDS,
)


# ── Route decision ───────────────────────────────────────────────────────────

@dataclass
class RouteDecision:
    """Output of ``route_query``. Consumed by ``query.py``."""

    route: str                                   # one of ROUTE_*
    reason: str = ""                             # short human-readable explanation
    budget_overrides: dict[str, float] | None = None
    use_metadata_lookup: bool = False
    use_keyword_fallback: bool = True            # default — page_scanner runs
    extra: dict[str, Any] = dc_field(default_factory=dict)


# Available routes.
ROUTE_METADATA   = "metadata"
ROUTE_TABLE      = "table_first"
ROUTE_CHART      = "chart_first"
ROUTE_TEXT       = "text_first"
ROUTE_KPI        = "kpi_first"
ROUTE_COMPARISON = "comparison"
ROUTE_DEFAULT    = "default"


# ── Heuristic patterns ───────────────────────────────────────────────────────

_METADATA_FIELD_TOKENS = (
    "cin", "gstin", "gst number", "gst no", "pan number", "pan no",
    "tan", "isin", "scrip code", "scrip symbol", "ticker",
    "registered office", "regd. office", "regd office",
    "email id", "email address", "phone number",
)

_TABLE_KEYWORDS = (
    "table", "row", "column", "cell",
    "revenue", "ebitda", "profit", "margin", "ratio", "percentage", "percent", "%",
    "year-on-year", "yoy", "qoq", "quarter on quarter", "yearly", "quarterly",
    "by region", "by segment", "by year",
    "how much", "how many", "what is the value", "what was the value",
)

_COMPARISON_KEYWORDS = (
    " vs ", " versus ", "compare", "difference between",
    "growth from", "change from", "between ", "across years",
    "year over year", "compared to", "compared with",
)

# Phrases that signal a definition / explanation question — the answer is
# almost always in a text paragraph, not a table or chart.
_TEXT_KEYWORDS = (
    "give me details", "details of", "details about",
    "explain", "describe", "what is the meaning",
    "tell me about", "what does", "definition of",
    "policy on", "policy for", "policy regarding",
    "how does", "how is", "what are the",
)

# Tokens that signal CHART (visual / proportion cues) and KPI (financial
# metric cues) routes are imported from ``lib/finance_aliases.py`` so the
# router and ``qa_engine/context/assembler.py`` cannot drift apart. Both
# include their full alias closure, so e.g. "earnings per share" and
# "eps" both route to KPI; "geographic mix" and "geo mix" both route to
# CHART.


# Budget overrides per route — ``ContextAssembler`` already supports these
# fractions. Routes only override; missing keys keep their config defaults.
_BUDGET_OVERRIDES: dict[str, dict[str, float]] = {
    ROUTE_TABLE: {
        "TABLE_BUDGET_FRACTION": 0.70,
        "TEXT_BUDGET_FRACTION":  0.20,
        "IMAGE_BUDGET_FRACTION": 0.10,
    },
    ROUTE_CHART: {
        "TABLE_BUDGET_FRACTION": 0.20,
        "TEXT_BUDGET_FRACTION":  0.25,
        "IMAGE_BUDGET_FRACTION": 0.55,
    },
    ROUTE_TEXT: {
        "TABLE_BUDGET_FRACTION": 0.15,
        "TEXT_BUDGET_FRACTION":  0.70,
        "IMAGE_BUDGET_FRACTION": 0.15,
    },
}


# ── Public API ───────────────────────────────────────────────────────────────

def route_query(query: str, intent: dict[str, Any] | None = None) -> RouteDecision:
    """Classify the query and return a ``RouteDecision``.

    Args:
        query:  Raw user query.
        intent: Optional QueryIntent dict (from ``QueryEngine.analyze``). When
                provided, ``intent['intent']`` short-circuits the heuristics.

    Returns:
        ``RouteDecision``. Never ``None``.
    """
    q = (query or "").lower()
    intent_label = (intent or {}).get("intent", "")

    # ── 1. Metadata route — explicit field name in the query ──
    if any(tok in q for tok in _METADATA_FIELD_TOKENS) or intent_label == "metadata_lookup":
        return RouteDecision(
            route=ROUTE_METADATA,
            reason="Query contains an exact metadata field name (CIN/GSTIN/Scrip/...).",
            use_metadata_lookup=True,
            use_keyword_fallback=False,
        )

    # ── 2. Chart route — explicit visual phrasing wins over generic financial terms ──
    # "revenue share breakdown" mentions revenue but is fundamentally a chart query.
    if any(kw in q for kw in _CHART_KEYWORDS):
        return RouteDecision(
            route=ROUTE_CHART,
            reason="Query asks about a chart / graph / breakdown.",
            budget_overrides=_BUDGET_OVERRIDES[ROUTE_CHART],
        )

    # ── 3. Comparison route — checked before table so "Compare X vs Y revenue"
    # routes to comparison (multi-hop) rather than plain table lookup.
    if intent_label == "comparison" or any(kw in q for kw in _COMPARISON_KEYWORDS):
        # Tables still give the underlying numbers — bias context toward tables.
        return RouteDecision(
            route=ROUTE_COMPARISON,
            reason="Comparison phrasing; multi-section / multi-doc retrieval.",
            budget_overrides=_BUDGET_OVERRIDES[ROUTE_TABLE],
        )

    # ── 4. KPI route — specific financial-metric / growth questions ──
    # Checked BEFORE the TEXT route so "details of revenue growth",
    # "explain EPS for FY24" and similar finance-flavoured explanations
    # still get the KPI rows prepended as evidence. Pure-explanation
    # queries that have no KPI keyword (e.g. "explain ESG strategy")
    # fall through to the TEXT route below.
    #
    # query.py honours this by loading kpi_engine/output/json/all_kpis.json
    # and prepending the top-matching KPI rows as evidence to the LLM. The
    # rest of the retrieval pipeline still runs alongside as backup.
    if any(kw in q for kw in _KPI_KEYWORDS) \
       or intent_label in ("financial_metric", "growth_trend"):
        return RouteDecision(
            route=ROUTE_KPI,
            reason="KPI / financial-metric question; prepend matching KPI rows from kpi_engine.",
            budget_overrides=_BUDGET_OVERRIDES[ROUTE_TABLE],
            extra={"kpi_first": True},
        )

    # ── 5. Text route — definition / explanation / summary questions ──
    # Reached only when no KPI keyword fired above, so this is a pure
    # explanation query whose answer lives in body paragraphs.
    if intent_label in ("explanation", "definition", "summary") \
       or any(kw in q for kw in _TEXT_KEYWORDS):
        return RouteDecision(
            route=ROUTE_TEXT,
            reason="Definition / explanation question; bias evidence toward text.",
            budget_overrides=_BUDGET_OVERRIDES[ROUTE_TEXT],
        )

    # ── 6. Table route — numeric query without visual or comparison cues ──
    if intent_label in ("table_lookup",) \
       or any(re.search(rf"\b{re.escape(kw.strip())}\b", q) for kw in _TABLE_KEYWORDS if kw.strip()) \
       or "%" in q:
        return RouteDecision(
            route=ROUTE_TABLE,
            reason="Numeric / table-style question; bias evidence toward tables.",
            budget_overrides=_BUDGET_OVERRIDES[ROUTE_TABLE],
        )

    # ── 7. Default route ──
    return RouteDecision(
        route=ROUTE_DEFAULT,
        reason="Generic question; default tree-search + keyword fallback.",
    )


def describe_route(decision: RouteDecision) -> str:
    """Short human-readable summary for verbose mode."""
    parts = [f"route={decision.route}"]
    if decision.reason:
        parts.append(f"reason={decision.reason!r}")
    if decision.use_metadata_lookup:
        parts.append("metadata_first=True")
    if decision.budget_overrides:
        parts.append(f"budget={decision.budget_overrides}")
    return "  ".join(parts)
