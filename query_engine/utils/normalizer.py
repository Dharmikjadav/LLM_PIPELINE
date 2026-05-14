"""
Query normalizer — clean and expand the raw user query before analysis.

Normalization steps:
  1. Strip whitespace, collapse multiple spaces.
  2. Lowercase.
  3. Remove common filler phrases that add noise.
  4. Expand financial / temporal abbreviations.

The normalized query is passed to both the rule-based classifiers and the
LLM prompt so the model reasons on cleaner text.
"""

from __future__ import annotations

import re

# ── Filler phrases to remove ───────────────────────────────────────────────────
_FILLERS = [
    r"please\s+(tell|show|explain|give)\s+(me\s+)?",
    r"can\s+you\s+(tell|show|explain|give)\s+(me\s+)?",
    r"i\s+want\s+to\s+know\s+",
    r"i\s+would\s+like\s+to\s+know\s+",
    r"could\s+you\s+",
    r"would\s+you\s+",
    r"help\s+me\s+understand\s+",
    r"what\s+do\s+you\s+know\s+about\s+",
]
_FILLER_RE = re.compile("|".join(_FILLERS), re.IGNORECASE)

# ── Abbreviation expansions (order matters — longer first) ────────────────────
_EXPANSIONS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\byoy\b", re.I),              "year over year"),
    (re.compile(r"\bqoq\b", re.I),              "quarter over quarter"),
    (re.compile(r"\bfy(\d{2,4})\b", re.I),      r"fiscal year \1"),
    (re.compile(r"\bq([1-4])\s*(\d{4})\b", re.I), r"Q\1 \2"),
    (re.compile(r"\bq([1-4])\b", re.I),         r"Q\1 quarter"),
    (re.compile(r"\bvs\.?\b", re.I),            "versus"),
    (re.compile(r"\bpct\b", re.I),              "percent"),
    (re.compile(r"%", re.I),                    " percent"),
    (re.compile(r"\bebitda\b", re.I),           "EBITDA"),
    (re.compile(r"\beps\b", re.I),              "earnings per share"),
    (re.compile(r"\bcapex\b", re.I),            "capital expenditure"),
    (re.compile(r"\bopex\b", re.I),             "operating expenditure"),
    (re.compile(r"\bp&l\b", re.I),              "profit and loss"),
    (re.compile(r"\bcogs\b", re.I),             "cost of goods sold"),
    (re.compile(r"\broi\b", re.I),              "return on investment"),
    (re.compile(r"\broe\b", re.I),              "return on equity"),
    (re.compile(r"\broc[ae]\b", re.I),          "return on capital"),
    (re.compile(r"\bpat\b", re.I),              "profit after tax"),
    (re.compile(r"\bpbt\b", re.I),              "profit before tax"),
    (re.compile(r"\bnpat\b", re.I),             "net profit after tax"),
    (re.compile(r"\bh1\b", re.I),               "first half"),
    (re.compile(r"\bh2\b", re.I),               "second half"),
    (re.compile(r"\bcsr\b", re.I),              "corporate social responsibility"),
    (re.compile(r"\bmd&a\b", re.I),             "management discussion and analysis"),
]


def normalize(query: str) -> str:
    """Return a cleaned, expanded version of *query*.

    Args:
        query: Raw user query string.

    Returns:
        Normalized string (lowercase, no filler, abbreviations expanded).
    """
    if not query:
        return ""

    text = query.strip()
    # Remove filler phrases.
    text = _FILLER_RE.sub("", text)
    # Expand abbreviations.
    for pattern, replacement in _EXPANSIONS:
        text = pattern.sub(replacement, text)
    # Collapse whitespace.
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text
