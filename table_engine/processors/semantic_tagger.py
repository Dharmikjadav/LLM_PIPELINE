"""
Keyword-based semantic column tagger and keyword extractor.

No LLM needed — pure keyword matching against domain-specific word lists.
Each table column is assigned one of:
  financial_metric | trend_metric | time_period | geographic |
  numeric_value    | text_label
"""

from __future__ import annotations

import re
import string

from table_engine.models.table_data import ExtractedTable

# ── Semantic rules ─────────────────────────────────────────────────────────────

SEMANTIC_RULES: dict[str, list[str]] = {
    "financial_metric": [
        "revenue", "sales", "profit", "income", "ebitda", "margin",
        "cost", "expense", "earnings", "dividend", "capex", "opex",
        "turnover", "gross", "net", "operating", "finance", "interest",
        "depreciation", "amortisation", "amortization", "tax", "pat", "pbt",
        "ebita", "ebit", "npat", "npatm", "roe", "roce", "roa",
        "assets", "liabilities", "equity", "debt", "cash", "investment",
        "expenditure", "spend", "budget", "allocation",
    ],
    "trend_metric": [
        "growth", "change", "increase", "decrease", "decline", "rise",
        "%", "percent", "yoy", "qoq", "rate", "cagr", "variation",
        "delta", "diff", "trend", "movement", "shift",
    ],
    "time_period": [
        "year", "quarter", "month", "fy", "q1", "q2", "q3", "q4",
        "date", "period", "h1", "h2", "fy21", "fy22", "fy23", "fy24",
        "2020", "2021", "2022", "2023", "2024", "2025",
        "jan", "feb", "mar", "apr", "may", "jun",
        "jul", "aug", "sep", "oct", "nov", "dec",
    ],
    "geographic": [
        "region", "country", "geography", "market", "territory",
        "asia", "europe", "india", "us", "usa", "uk", "china",
        "global", "domestic", "international", "export", "import",
        "north", "south", "east", "west", "apac", "emea", "latam",
        "africa", "americas",
    ],
}

_NUMERIC_RE = re.compile(r"^[-+]?[\d.,]+\s*%?$")


def tag_column(header: str, sample_values: list[str]) -> str:
    """Assign a semantic type to a column.

    Args:
        header:        Column header string.
        sample_values: A sample of (non-empty) cell values from that column.

    Returns:
        One of the semantic type strings.
    """
    h_lower = header.lower().strip()

    for sem_type, keywords in SEMANTIC_RULES.items():
        for kw in keywords:
            if kw in h_lower:
                return sem_type

    # Fallback: check whether the sample values are mostly numeric.
    if sample_values:
        numeric_count = sum(1 for v in sample_values if _NUMERIC_RE.match(v.strip()))
        if numeric_count / len(sample_values) >= 0.7:
            return "numeric_value"

    return "text_label"


def tag_table(table: ExtractedTable) -> dict[str, str]:
    """Return a {column_name: semantic_type} mapping for the table.

    Updates table.column_semantics in-place and also returns the dict.
    """
    semantics: dict[str, str] = {}
    rows = table.rows

    for col_i, header in enumerate(table.headers):
        sample: list[str] = [
            r[col_i] for r in rows if col_i < len(r) and r[col_i].strip()
        ][:10]  # sample up to 10 values
        semantics[header] = tag_column(header, sample)

    table.column_semantics = semantics
    return semantics


# ── Standalone vs Consolidated view ────────────────────────────────────────

# Word-boundary patterns. The regex avoids false positives like "stand-
# alone tablet" by requiring the financial-statement context (we still
# get `True` for "Standalone Statement of Profit and Loss" because the
# token still matches and the table is in fact the standalone view).
_STANDALONE_RE = re.compile(r"\bstand\s*-?\s*alone\b", re.IGNORECASE)
_CONSOLIDATED_RE = re.compile(r"\bconsolidated\b", re.IGNORECASE)


def _detect_view_in_text(text: str) -> str | None:
    """Return ``"standalone"`` / ``"consolidated"`` / ``None`` for one blob."""
    if not text:
        return None
    has_std = bool(_STANDALONE_RE.search(text))
    has_con = bool(_CONSOLIDATED_RE.search(text))
    if has_std and not has_con:
        return "standalone"
    if has_con and not has_std:
        return "consolidated"
    # Both or neither — caller falls back to the next signal source.
    return None


def tag_view(table: ExtractedTable) -> str | None:
    """Detect whether a table is the *standalone* or *consolidated* view.

    Probes, in order:
      1. ``table.title`` — usually carries the statement caption.
      2. ``table.headers`` — sub-header rows sometimes carry "Standalone".
      3. ``table.rows[0]`` — when extraction merges the caption into the
         first data row, the keyword ends up there.

    Sets ``table.view`` in place and also returns the value so callers can
    chain it. Returns ``None`` when no signal is present (which is the
    normal case for operational tables that aren't view-bearing).
    """
    # 1. Title.
    v = _detect_view_in_text(table.title or "")
    if v is not None:
        table.view = v
        return v

    # 2. Headers (joined into one blob — order doesn't matter here).
    v = _detect_view_in_text(" ".join(table.headers or []))
    if v is not None:
        table.view = v
        return v

    # 3. First row (defensive — when the caption leaked into the grid).
    if table.rows:
        v = _detect_view_in_text(" ".join(table.rows[0] or []))
        if v is not None:
            table.view = v
            return v

    table.view = None
    return None


def extract_keywords(table: ExtractedTable) -> list[str]:
    """Extract searchable keywords from title, headers, and column semantics.

    Returns a deduplicated, lowercased list ready for tree search integration.
    """
    stopwords = {
        "the", "a", "an", "of", "and", "or", "in", "to", "for",
        "with", "by", "at", "on", "is", "are", "was", "were",
        "be", "been", "being", "as", "it", "its",
    }

    tokens: set[str] = set()

    # Title words.
    for word in re.split(r"[\s\W]+", table.title.lower()):
        word = word.strip(string.punctuation)
        if len(word) > 2 and word not in stopwords:
            tokens.add(word)

    # Header words.
    for header in table.headers:
        for word in re.split(r"[\s/\W]+", header.lower()):
            word = word.strip(string.punctuation)
            if len(word) > 2 and word not in stopwords:
                tokens.add(word)

    # Column semantic types (the type names themselves are useful keywords).
    for sem_type in table.column_semantics.values():
        tokens.add(sem_type.replace("_", " "))

    # Units.
    if table.units:
        for word in table.units.lower().split():
            tokens.add(word)

    table.keywords = sorted(tokens)
    return table.keywords
