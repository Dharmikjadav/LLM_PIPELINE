"""
Regex-based entity extractor.

Extracts structured entities from the normalized query:
  regions, companies, products, years, currencies, departments, metrics.

Used as:
  1. Pre-fill hints for the LLM prompt (reduces hallucination).
  2. Full fallback when Ollama is unavailable.
"""

from __future__ import annotations

import re

from lib.finance_aliases import ALIASES as _FINANCE_ALIASES

# ── Entity lists ───────────────────────────────────────────────────────────────

_REGIONS: list[str] = [
    "asia", "asia pacific", "apac", "europe", "emea", "north america",
    "latin america", "latam", "south america", "africa", "middle east",
    "india", "china", "japan", "us", "usa", "united states", "uk",
    "united kingdom", "germany", "france", "brazil", "russia", "australia",
    "southeast asia", "domestic", "international", "global", "rest of world",
    "row", "india subcontinent",
]

_DEPARTMENTS: list[str] = [
    "r&d", "research and development", "sales", "marketing", "operations",
    "finance", "hr", "human resources", "it", "supply chain", "manufacturing",
    "legal", "compliance", "audit", "board", "management", "executive",
    "corporate", "retail", "institutional", "wholesale", "consumer",
    "pharmaceutical", "specialty", "generics", "branded",
]

_METRICS: list[str] = [
    "revenue", "sales", "profit", "net profit", "gross profit",
    "ebitda", "ebit", "pat", "pbt", "npat", "earnings", "margin",
    "gross margin", "operating margin", "net margin", "income",
    "cash flow", "free cash flow", "fcf", "capex", "opex",
    "debt", "equity", "return on equity", "return on capital",
    "return on investment", "roi", "roe", "roc", "dividend",
    "eps", "earnings per share", "book value", "market cap",
    "cost", "expenditure", "expense", "investment", "growth",
    "market share", "volume", "units", "shipments",
]

# Compiled patterns
_YEAR_RE = re.compile(
    r"\b(fy\s*\d{2,4}|fiscal year \d{2,4}|q[1-4]\s*\d{0,4}|"
    r"(?:19|20)\d{2}(?:\s*[-–]\s*(?:19|20)?\d{2})?)\b",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(
    r"\b(usd|eur|inr|gbp|jpy|cny|aud|cad|chf|sgd)\b|[\$€₹£¥]",
    re.IGNORECASE,
)
# Proper nouns that might be company names (Title Case words NOT in other lists)
_COMPANY_RE = re.compile(
    r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)"
    r"(?:\s+(?:Ltd|Limited|Inc|Corp|Corporation|Pvt|Private|Pharmaceuticals?|"
    r"Industries|Group|Holdings|Technologies|Solutions|Systems))?\b"
)


def extract_entities(query: str) -> dict[str, list[str]]:
    """Extract named entities from *query* using regex rules.

    Args:
        query: Normalized (lowercase) query string.

    Returns:
        Dict with keys: regions, companies, products, years,
                        currencies, departments, metrics.
    """
    q_lower = query.lower()
    original = query  # keep original for company name case

    regions = _match_list(q_lower, _REGIONS)
    departments = _match_list(q_lower, _DEPARTMENTS)
    metrics = _match_list(q_lower, _METRICS)
    years = [m.group().strip() for m in _YEAR_RE.finditer(query)]
    currencies = [_normalise_currency(m.group()) for m in _CURRENCY_RE.finditer(query)]

    # Deduplicate while preserving order.
    return {
        "regions":     _dedup(regions),
        "companies":   [],   # LLM handles company names better; regex is too noisy
        "products":    [],   # same — domain-specific product names need LLM
        "years":       _dedup(years),
        "currencies":  _dedup(currencies),
        "departments": _dedup(departments),
        "metrics":     _dedup(metrics),
    }


# Synonyms for keyword expansion now come from ``lib/finance_aliases.py``
# (symmetric closure across geography + KPI + finance jargon). This was
# previously a small local one-directional map; consolidating into the SSOT
# means an "EPS" query expands to "earnings per share" AND vice versa, so
# downstream page-scanner / scorer hit sections regardless of which form
# the document uses.


def extract_keywords(query: str, entities: dict[str, list]) -> list[str]:
    """Derive search keywords by combining significant query words and entities.

    Preserves hyphenated and numeric tokens (e.g. "COVID-19", "FY21", "Q3-2024")
    so the page scanner can substring-match them against the actual document
    text. Also expands a small synonym map for high-value financial terms.

    Args:
        query:    Normalized query string.
        entities: Output of extract_entities().

    Returns:
        Deduplicated list of keyword strings (3–10 items).
    """
    # Start with all detected entity values.
    kw: list[str] = []
    for values in entities.values():
        kw.extend(values)

    # Stopwords — single-word fillers that shouldn't be keywords.
    stopwords = {
        "what", "was", "were", "the", "for", "and", "or", "in", "of",
        "to", "a", "an", "is", "are", "did", "does", "how", "much",
        "many", "their", "this", "that", "with", "by", "from", "about",
        "which", "when", "where", "who", "why", "can", "could", "would",
        "tell", "show", "explain", "give", "please", "me", "us",
        "details", "detail", "information", "data",
    }

    # Pull tokens that may include hyphens / digits — the previous
    # ``[a-z]{4,}`` pattern lost "COVID-19" and "FY21" entirely.
    for token in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", query):
        token_l = token.lower()
        if token_l in stopwords:
            continue
        # Drop pure digit suffixes from words shorter than 4 alphas.
        if len(re.sub(r"[^A-Za-z]", "", token_l)) < 3:
            continue
        kw.append(token_l)
        # Also keep the alpha-only stem so both "covid-19" AND "covid"
        # participate in matching against the document.
        alpha_only = re.sub(r"[^A-Za-z]", "", token_l)
        if alpha_only and alpha_only != token_l and alpha_only not in stopwords:
            kw.append(alpha_only)

    # Synonym expansion via the SSOT alias closure.
    expanded: list[str] = list(kw)
    for k in kw:
        kl = k.lower().strip()
        if not kl:
            continue
        for syn in _FINANCE_ALIASES.get(kl, ()):
            expanded.append(syn)

    return _dedup(expanded)[:10]  # cap at 10


# ── Helpers ───────────────────────────────────────────────────────────────────

def _match_list(text: str, terms: list[str]) -> list[str]:
    """Return terms from *terms* found as whole words in *text*."""
    found: list[str] = []
    for term in terms:
        pattern = r"\b" + re.escape(term) + r"\b"
        if re.search(pattern, text, re.IGNORECASE):
            found.append(term.title() if " " in term else term.capitalize())
    return found


def _normalise_currency(raw: str) -> str:
    _MAP = {"$": "USD", "€": "EUR", "₹": "INR", "£": "GBP", "¥": "JPY"}
    return _MAP.get(raw, raw.upper())


def _dedup(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out
