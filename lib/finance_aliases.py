"""
Single source of truth for finance / domain alias expansion.

Why
───
Before this module, three different layers of the pipeline kept their own
alias maps:
  - ``tree_search/scorer.py::_ENTITY_ALIASES`` (geography + EBITDA only)
  - ``tree_search/page_scanner.py::_FINANCE_SYNONYMS`` (one-directional)
  - ``query_engine/entity_extractor.py::_SYNONYMS`` (only used for keywords)
plus chart and KPI keyword sets duplicated in ``lib/query_router.py`` and
``qa_engine/context/assembler.py`` that drifted apart over time.

Symptom: a section titled "Earnings Per Share Analysis" did not match a
query carrying entity ``eps``; "net income" queries missed PAT-heavy
sections; "geographic mix" got TABLE budget on one path and CHART budget
on another.

This module centralises:
  * ``ALIASES``        — symmetric closure: ``{term: [equivalent_terms...]}``
  * ``expand_term``    — single-term expansion to set
  * ``expand_terms``   — list expansion (preserves order, dedups)
  * ``CHART_KEYWORDS`` — visual / chart cues (router + assembler share this)
  * ``KPI_KEYWORDS``   — financial-metric cues (router uses this)
  * ``FINANCE_TERMS``  — every term mentioned anywhere here, lowercased

Any module that needs alias expansion or chart/KPI gating imports from
this file. Do not re-define alias data anywhere else.
"""

from __future__ import annotations

from typing import Iterable


# ── Alias groups (each set is mutually equivalent) ──────────────────────────
# Keep entries lowercase. Multi-word phrases are allowed. Hyphens normalised.
# The closure is built once at import time into the ALIASES dict below.

_ALIAS_GROUPS: list[set[str]] = [
    # ── Per-share / earnings ──
    {"eps", "earnings per share"},
    {"bvps", "book value per share"},
    {"dps", "dividend per share"},

    # ── Profit / income ──
    {
        "pat", "profit after tax", "net profit", "net income",
        "profit for the year", "profit for the period",
    },
    {"pbt", "profit before tax", "income before tax"},
    {"gross profit", "gross income"},
    {"operating profit", "operating income", "operating earnings"},
    {
        "ebitda",
        "earnings before interest tax depreciation amortization",
        "earnings before interest, tax, depreciation and amortization",
        "operating profit before depreciation",
    },
    {"ebit", "earnings before interest and tax"},

    # ── Margins ──
    {"gross margin", "gross profit margin"},
    {"net margin", "net profit margin", "pat margin"},
    {"operating margin", "ebit margin", "operating profit margin"},
    {"ebitda margin"},

    # ── Returns ──
    {"roe", "return on equity"},
    {"roce", "return on capital employed"},
    {"roa", "return on assets"},
    {"roi", "return on investment"},
    {"roic", "return on invested capital"},

    # ── Revenue / topline ──
    {
        "revenue", "turnover", "sales", "income from operations",
        "revenue from operations", "net sales", "topline", "gross sales",
    },
    {"segment revenue", "segment turnover"},

    # ── Growth metrics ──
    {"cagr", "compound annual growth rate"},
    {"yoy", "year-on-year", "year on year", "y-o-y", "year over year"},
    {"qoq", "quarter-on-quarter", "quarter on quarter", "q-o-q"},
    {"growth", "expansion", "increase"},

    # ── Funds / AUM (financial services) ──
    {"aum", "assets under management"},
    {"nav", "net asset value"},
    {"sip", "systematic investment plan"},

    # ── Recurring-revenue (SaaS / subscription) ──
    {"arr", "annual recurring revenue"},
    {"mrr", "monthly recurring revenue"},
    {"arpu", "average revenue per user"},
    {"ltv", "lifetime value", "customer lifetime value"},
    {"cac", "customer acquisition cost"},

    # ── E-commerce ──
    {"gmv", "gross merchandise value"},
    {"aov", "average order value"},

    # ── Cash flow ──
    {"fcf", "free cash flow"},
    {"fcff", "free cash flow to firm"},
    {"fcfe", "free cash flow to equity"},
    {"ocf", "operating cash flow", "cash from operations",
     "cash flow from operations"},
    {"icf", "investing cash flow", "cash flow from investing"},
    {"ffcf", "financing cash flow", "cash flow from financing"},

    # ── Capital / spend ──
    {"capex", "capital expenditure", "capital investment", "capital spend"},
    {"opex", "operating expenditure", "operating expenses"},
    {"r&d", "research and development", "r and d", "research & development",
     "r&d expenditure", "r&d spend"},

    # ── Debt / leverage ──
    {"borrowings", "loan", "loans", "ecb", "term loan", "debt",
     "total debt"},
    {"net debt"},
    {"de ratio", "debt to equity ratio", "debt-to-equity"},

    # ── Working capital / inventory ──
    {"wc", "working capital"},
    {"inventory", "inventories", "stock", "stocks"},
    {"receivables", "trade receivables", "accounts receivable"},
    {"payables", "trade payables", "accounts payable"},

    # ── Provisions / contingencies ──
    {"provision", "provisions", "contingent liability",
     "contingent liabilities"},
    {"deferred tax", "deferred tax liability", "deferred tax asset"},
    {"mat credit", "minimum alternate tax credit"},

    # ── Tax ──
    {"effective tax rate", "etr"},

    # ── Hedging / derivatives ──
    {"hedge", "hedges", "hedging", "hedge accounting",
     "derivatives designated as hedges", "hedging instrument"},
    {"fair value", "fair value through profit", "fair value hedge"},
    {"derivative", "derivatives", "derivative instrument",
     "forward contract", "swap"},

    # ── Leases (Ind AS 116 / IFRS 16) ──
    {"lease", "leases", "lease liability", "right-of-use", "rou asset"},

    # ── Dividend ──
    {"dividend", "dividends", "dividend per share", "dividend declared",
     "dividend payout"},

    # ── Operational ──
    {"utilization", "utilisation", "utilization rate", "utilisation rate"},
    {"depreciation", "amortization", "amortisation", "impairment",
     "depreciation and amortization"},
    {"market share", "market_share"},

    # ── Geographic ──
    {"asia pacific", "apac", "asia-pacific", "asia pac"},
    {"emea", "europe middle east africa"},
    {
        "north america", "us", "usa", "u.s.", "u.s.a", "u.s.a.",
        "united states", "united states of america",
    },
    {"united kingdom", "uk", "u.k.", "britain", "great britain"},
    {"row", "rest of world", "row markets"},
    {"latam", "latin america", "south america"},

    # ── Management titles ──
    {"managing director", "md"},
    {"chief executive officer", "ceo"},
    {"chief financial officer", "cfo"},
    {"chief operating officer", "coo"},
    {"chief technology officer", "cto"},

    # ── Pandemic (still relevant for FY20-22 reports) ──
    {"covid-19", "covid", "covid19", "coronavirus", "pandemic"},

    # ── Industry-flavoured ──
    {"specialty", "specialty products", "branded"},
    {"generics", "generic", "branded generics"},
    {"healthcare", "health care", "medical", "pharma"},
    {"consumer", "retail", "branded"},
]


def _build_alias_dict(groups: list[set[str]]) -> dict[str, list[str]]:
    """Symmetric closure: for each term, list every co-group term."""
    out: dict[str, list[str]] = {}
    for group in groups:
        members = [m.lower() for m in group]
        for term in members:
            others = [m for m in members if m != term]
            if not others:
                continue
            existing = out.setdefault(term, [])
            for o in others:
                if o not in existing:
                    existing.append(o)
    return out


# Public alias dict — same shape as the legacy ``_ENTITY_ALIASES`` in
# ``tree_search/scorer.py``: ``{term: [equivalent_terms...]}``.
ALIASES: dict[str, list[str]] = _build_alias_dict(_ALIAS_GROUPS)


def expand_term(term: str) -> list[str]:
    """Return ``term`` plus every alias (case-folded, deduped, term first)."""
    if not term:
        return []
    t = term.lower().strip()
    if not t:
        return []
    out = [t]
    for alias in ALIASES.get(t, ()):
        if alias not in out:
            out.append(alias)
    return out


def expand_terms(terms: Iterable[str]) -> list[str]:
    """Order-preserving alias closure over an iterable of terms."""
    seen: set[str] = set()
    out: list[str] = []
    for t in terms:
        for x in expand_term(t):
            if x not in seen:
                seen.add(x)
                out.append(x)
    return out


# ── Chart / visual cue keywords (router + assembler share this) ─────────────
# Union of the previously diverging sets in lib/query_router.py and
# qa_engine/context/assembler.py. Anything visual / proportion-flavoured.

CHART_KEYWORDS: frozenset[str] = frozenset({
    "chart", "graph", "graphs", "charts",
    "pie", "donut", "bar chart", "line chart", "histogram",
    "stacked bar", "stacked chart", "area chart", "scatter plot",
    "revenue share", "business mix", "geographic mix", "geo mix",
    "breakdown", "distribution", "split", "composition",
    "share of", "proportion of", "proportion", "percentage",
    "segment", "segments", "geography", "geographic",
    "mix",
})


# ── KPI / financial-metric cues (router uses this) ──────────────────────────
# Includes all canonical aliases for the major KPIs plus growth / cash-flow
# / debt / R&D / capex / dividend cues. Built from _ALIAS_GROUPS so adding
# a new alias group automatically expands KPI routing too.

_KPI_GROUP_TRIGGERS = {
    # Core finance KPIs
    "eps", "pat", "pbt", "ebitda", "ebit",
    "gross profit", "operating profit",
    "gross margin", "net margin", "operating margin", "ebitda margin",
    "roe", "roce", "roa", "roi", "roic",
    "revenue", "segment revenue",
    "cagr", "yoy", "qoq", "growth",
    "aum", "nav", "arr", "mrr", "arpu", "ltv", "cac",
    "gmv", "aov",
    "fcf", "fcff", "fcfe", "ocf",
    "capex", "opex", "r&d",
    "borrowings", "net debt", "de ratio",
    "wc", "inventory", "receivables", "payables",
    "dividend", "bvps", "dps",
}


def _build_kpi_keywords() -> frozenset[str]:
    """KPI keywords = closure of every member in every KPI alias group."""
    out: set[str] = set()
    for trigger in _KPI_GROUP_TRIGGERS:
        for term in expand_term(trigger):
            out.add(term)
    # Hand-add a few bare numeric-flavoured tokens that don't belong to any
    # group but signal a KPI question.
    out.update({
        "earnings", "income", "expense", "expenses", "expenditure",
        "cost", "costs",
        "year-on-year", "year on year",
    })
    return frozenset(out)


KPI_KEYWORDS: frozenset[str] = _build_kpi_keywords()


# ── All terms (for entity-pattern matching layers) ──────────────────────────

FINANCE_TERMS: frozenset[str] = frozenset(
    term for group in _ALIAS_GROUPS for term in group
)


# ── Period canonicalisation ─────────────────────────────────────────────────

import re as _re  # noqa: E402  — kept local; this module loads heavy data above


_FY_RE      = _re.compile(r"(?:^|[^a-z])fy\s*[-_/ ]?\s*(\d{2}|\d{4})\b", _re.IGNORECASE)
_FY_RANGE_RE = _re.compile(
    r"(?:^|[^a-z])fy\s*[-_/ ]?\s*(\d{2,4})\s*[-/]\s*(\d{2,4})\b", _re.IGNORECASE
)
_QUARTER_RE = _re.compile(r"(?:^|[^a-z])q\s*([1-4])(?=\D|$)", _re.IGNORECASE)
_YEAR_RE    = _re.compile(r"\b(20\d{2}|19\d{2})\b")


def canonicalize_period(s: str) -> tuple[str, int | None]:
    """Return ``(year, quarter)`` for a free-form period string.

    Maps every form the corpus uses to one canonical 4-digit year:

      * ``"2023"``         → (``"2023"``, None)
      * ``"FY23"``         → (``"2023"``, None)
      * ``"FY 2023"``      → (``"2023"``, None)
      * ``"FY 2022-23"``   → (``"2023"``, None)  — ends 2023
      * ``"Q4 FY24"``      → (``"2024"``, 4)
      * ``"Q3 2023"``      → (``"2023"``, 3)
      * ``"Q1FY 24-25"``   → (``"2025"``, 1)
      * ``"foo"``          → (``""``, None)

    Used by both kpi_engine writers (so written rows have stable years) and
    lib.kpi_lookup readers (so a "FY23" query hits a row written as "2023").
    """
    if not s:
        return "", None
    text = str(s).strip()

    quarter: int | None = None
    qm = _QUARTER_RE.search(text)
    if qm:
        try:
            quarter = int(qm.group(1))
        except ValueError:
            quarter = None

    year = ""

    # FY range like "FY 2022-23", "FY 2022-2023", "FY22-23" — pick the END year.
    rm = _FY_RANGE_RE.search(text)
    if rm:
        a, b = rm.group(1), rm.group(2)
        if len(b) == 2:
            # "23" → derive century from a. When ``a`` is itself a 2-digit
            # number, assume 21st century (matches the rest of the corpus).
            try:
                if len(a) == 2:
                    century = 2000
                else:
                    century = int(a) // 100 * 100
                year = str(century + int(b))
            except ValueError:
                year = ""
        else:
            year = b

    # Plain FY like "FY24" / "FY 2024".
    if not year:
        fm = _FY_RE.search(text)
        if fm:
            v = fm.group(1)
            if len(v) == 2:
                # "23" → assume 21st century.
                year = "20" + v
            else:
                year = v

    # Bare 4-digit year as a final fallback.
    if not year:
        ym = _YEAR_RE.search(text)
        if ym:
            year = ym.group(1)

    return year, quarter
