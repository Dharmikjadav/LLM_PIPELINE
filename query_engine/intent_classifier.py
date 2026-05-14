"""
Rule-based intent classifier.

Used as:
  1. A pre-fill hint sent to the LLM to reduce hallucination.
  2. A full fallback when Ollama is unavailable.

Priority: rules are evaluated top-to-bottom; first match wins.
Default intent when nothing matches: "explanation".
"""

from __future__ import annotations

import re

from query_engine.models.query_intent import INTENT_TYPES

# ── Rule table ─────────────────────────────────────────────────────────────────
# Each entry: (intent_label, [keyword/phrase patterns])
# Patterns are matched case-insensitively against the normalized query.

_RULES: list[tuple[str, list[str]]] = [
    # Metadata lookup runs FIRST so direct field queries skip tree-search.
    ("metadata_lookup", [
        r"\bcin\b", r"\bgstin\b", r"\bgst\s+number\b", r"\bgst\s+no\b",
        r"\bscrip\s+code\b", r"\bscrip\s+symbol\b", r"\btickers?\b",
        r"\bisin\b", r"\bpan\s+(?:number|no)\b", r"\btan\s+(?:number|no)\b",
        r"\bregistered\s+office\b", r"\bregd\.?\s+office\b",
        r"\bemail\s+(?:id|address)\b",
        r"\b(what is|whats|what's|give me|tell me)\s+(?:the\s+)?"
        r"(cin|gstin|gst|pan|scrip|isin|email|phone|website)\b",
    ]),
    ("page_reference", [
        r"\bon page\b", r"\bsee page\b", r"\bpage number\b", r"\bfound on page\b",
    ]),
    ("table_lookup", [
        r"\btable\b", r"\bfigure\b", r"\bchart\b", r"\bdata for\b",
        r"\bshow me the numbers\b", r"\braw data\b",
        # Table-row formulas like "(D + E)", "(F + G)", "(B/A)", "(B + C)"
        # — these only appear inside tables as row / column identifiers.
        # Strongest possible signal that the user wants exact table values.
        # Query is lowercased before matching so the class is [a-z].
        r"\([a-z]\s*[+/\-×]\s*[a-z]\)",
        # BRSR / financial-statement table caption boilerplate.
        r"\bdetails\s+as\s+at\b",
        r"\bdetails\s+at\s+the\s+end\s+of\b",
        # "extract" combined with any table-row label or schedule reference.
        r"\bextract\b\s+\S+.+\b(of|from)\b",
        r"\blist\s+(?:the\s+)?(?:values|values for|rows|all values)\b",
    ]),
    ("yes_no", [
        r"^(is|are|was|were|did|does|do|has|have|will|can|could|should)\b",
        r"\bis it\b", r"\bdoes it\b", r"\bdid they\b", r"\bwas there\b",
    ]),
    ("definition", [
        r"\bwhat is\b", r"\bwhat are\b", r"\bdefine\b", r"\bmeaning of\b",
        r"\bexplain what\b", r"\bdefinition\b", r"\bwhat does .+ mean\b",
        r"\bwhat does .+ stand for\b",
        r"\bgive me .* details of\b", r"\bfull details of\b",
    ]),
    ("comparison", [
        r"\bcompare\b", r"\bversus\b", r"\bvs\b", r"\bdifference between\b",
        r"\bbetter than\b", r"\bhigher than\b", r"\blower than\b",
        r"\bmore than\b", r"\bless than\b", r"\brelative to\b",
    ]),
    ("growth_trend", [
        r"\bgrowth\b", r"\bgrew\b", r"\bincreas\b", r"\bdeclin\b",
        r"\brise\b", r"\bfall\b", r"\btrend\b", r"\byear over year\b",
        r"\bquarter over quarter\b", r"\bperformance over\b",
        r"\bchange in\b", r"\bup by\b", r"\bdown by\b",
    ]),
    ("financial_metric", [
        r"\brevenue\b", r"\bsales\b", r"\bprofit\b", r"\bebitda\b",
        r"\bearnings\b", r"\bmargin\b", r"\bincome\b", r"\bcash flow\b",
        r"\bdebt\b", r"\bequity\b", r"\bdividend\b", r"\bcapital\b",
        r"\breturn on\b", r"\bcost of\b", r"\bexpenditure\b",
    ]),
    ("summary", [
        r"\bsummar\b", r"\boverview\b", r"\bbrief\b", r"\bhighlight\b",
        r"\bkey points\b", r"\bmain points\b", r"\bwhat happened\b",
        r"\btell me about\b", r"\bdescribe\b",
    ]),
]

_DEFAULT_INTENT = "explanation"


def classify_intent(query: str) -> str:
    """Return the best-matching intent label for *query*.

    Args:
        query: Normalized query string.

    Returns:
        One of the INTENT_TYPES strings.
    """
    q = query.lower()
    for intent, patterns in _RULES:
        for pat in patterns:
            if re.search(pat, q):
                return intent
    return _DEFAULT_INTENT


def intent_requires_table(intent: str, query: str) -> bool:
    """Return True if this intent/query likely needs table data."""
    if intent in ("table_lookup", "financial_metric"):
        return True
    table_signals = [r"\bnumber\b", r"\bfigure\b", r"\bstatistic\b",
                     r"\bhow much\b", r"\bhow many\b", r"\bquantit\b"]
    return any(re.search(p, query, re.I) for p in table_signals)


def intent_requires_comparison(intent: str, query: str) -> bool:
    """Return True if this intent/query involves comparison."""
    if intent == "comparison":
        return True
    cmp_signals = [r"\bversus\b", r"\bvs\b", r"\bcompare\b", r"\brelative\b",
                   r"\bhigher\b", r"\blower\b", r"\bdifference\b", r"\bgrowth\b"]
    return any(re.search(p, query, re.I) for p in cmp_signals)


def infer_answer_type(intent: str, query: str) -> str:
    """Infer the expected answer type from intent and query signals."""
    if intent == "yes_no":
        return "yes_no"
    if intent == "table_lookup":
        return "table_values"
    if re.search(r"\bpercent\b|%|ratio\b|\brate\b|\bmargin\b", query, re.I):
        return "percentage"
    if re.search(r"\bhow much\b|\bhow many\b|\bamount\b|\bvalue\b|\bnumber\b", query, re.I):
        return "numeric"
    if re.search(r"\btrend\b|\bover time\b|\bhistor\b|\bquarter\b|\byear\b", query, re.I):
        return "multi_page_reasoning"
    if intent == "growth_trend":
        return "numeric"
    if intent == "financial_metric":
        return "numeric"
    if intent in ("definition", "explanation", "summary"):
        return "text_explanation"
    return "text_explanation"
