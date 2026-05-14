"""Direct KPI lookup — answers financial-metric queries without an LLM call.

Mirrors :mod:`lib.metadata_lookup`. The KPI engine has already extracted
canonical KPIs (revenue, EBITDA, EPS, …) per page with confidence scores
to ``kpi_engine/output/json/all_kpis.json``. When the user's query names
a known KPI (alias-matched against ``lib.finance_aliases``) and optionally
a fiscal year, we return the highest-confidence row directly — exact by
construction, latency ~10 ms.

When no row matches, ``lookup`` returns ``None`` and the caller falls
through to the normal tree-search + LLM path (KPI rows are still
prepended as evidence by ``query.py`` because the router signals
``extra={"kpi_first": True}``).

The KPI catalog already covers the canonical names; this module only adds
the *runtime* matching layer that connects the user's query to a row.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Iterable

from lib.finance_aliases import ALIASES as _FINANCE_ALIASES


# Pre-computed alias → canonical map. ``ALIASES`` is symmetric closure
# (eps→[earnings per share, ...] and earnings per share→[eps, ...]),
# so we resolve "did the query mention a KPI?" by looking up each token
# / phrase against the alias keys.
_KPI_CANONICALS: tuple[str, ...] = (
    "revenue", "sales", "ebitda", "ebit", "operating income",
    "net profit", "net income", "pat", "profit after tax",
    "gross profit", "gross margin", "operating margin",
    "ebitda margin", "net margin",
    "eps", "earnings per share",
    "roe", "roce", "roa",
    "capex", "free cash flow", "fcf", "operating cash flow",
    "debt", "net debt", "total debt",
    "dividend", "dividend per share",
    "working capital", "cash and equivalents",
    "total assets", "total liabilities",
    "book value", "shareholders equity",
    "cagr", "yoy", "growth",
)

# Year patterns that the KPI engine writes into the ``year`` field.
# Matches FY24, FY2024, 2024, Q3 FY25, etc. Captures the year token only.
_YEAR_RE = re.compile(
    r"\b(?:fy\s*)?20(?:\d{2})\b|\bfy\s*\d{2,4}\b|\bfiscal\s*\d{4}\b",
    re.IGNORECASE,
)


# ── Result type ──────────────────────────────────────────────────────────────


class KPIHit(dict):
    """Successful KPI lookup. Dict-compatible for easy serialisation."""

    @property
    def kpi_name(self) -> str:        return self["kpi_name"]
    @property
    def kpi_canonical(self) -> str:   return self["kpi_canonical"]
    @property
    def value_raw(self) -> str:       return self["value_raw"]
    @property
    def value(self) -> float | None:  return self.get("value")
    @property
    def unit(self) -> str:            return self.get("unit", "")
    @property
    def year(self) -> str | None:     return self.get("year")
    @property
    def page(self) -> int:            return int(self.get("page", 0))
    @property
    def page_number(self) -> int:     return int(self.get("page", 0))
    @property
    def confidence(self) -> float:    return float(self.get("confidence", 0.0))
    @property
    def source_type(self) -> str:     return self.get("source_type", "")


# ── Trigger detection ────────────────────────────────────────────────────────


def looks_like_kpi_query(query: str) -> bool:
    """Cheap pre-check: is this query likely answerable from KPIs alone?

    Returns False for short / empty queries and queries with no canonical
    KPI keyword. Used by ``query.py`` to decide whether to attempt the
    fast-path before spinning up tree search.
    """
    if not query:
        return False
    q = query.lower().strip()
    if len(q) < 4 or len(q) > 200:
        return False
    # Match against canonical KPI tokens or any alias key.
    if any(c in q for c in _KPI_CANONICALS):
        return True
    for alias in _FINANCE_ALIASES.keys():
        if " " in alias and alias in q:
            return True
    return False


# ── Index loader ─────────────────────────────────────────────────────────────


def _load_kpi_rows(kpis_dir: str) -> list[dict[str, Any]]:
    """Read kpi_engine output. Tolerant of missing files."""
    path = os.path.join(kpis_dir, "json", "all_kpis.json")
    if not os.path.isfile(path):
        return []
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get("kpis", []) or data.get("rows", []) or []
    return []


def _query_canonicals(query: str) -> list[str]:
    """Return canonical KPI names the query mentions, in priority order."""
    q = query.lower()
    hits: list[str] = []
    seen: set[str] = set()
    # First pass: full canonical names appearing in the query.
    for canon in _KPI_CANONICALS:
        if canon in q and canon not in seen:
            seen.add(canon)
            hits.append(canon)
    # Second pass: alias-driven expansion (e.g. "PAT" → "net profit").
    for token in re.findall(r"[a-z][a-z\s]*[a-z]|[a-z]", q):
        token = token.strip()
        for alias_target in _FINANCE_ALIASES.get(token, ()):
            if alias_target in _KPI_CANONICALS and alias_target not in seen:
                seen.add(alias_target)
                hits.append(alias_target)
    return hits


def _query_years(query: str) -> list[str]:
    """Pull every fiscal-year token the user mentioned."""
    return [m.group(0).upper().replace(" ", "") for m in _YEAR_RE.finditer(query)]


def _row_matches(
    row: dict[str, Any],
    canonicals: list[str],
    years: list[str],
) -> tuple[bool, float]:
    """Return (matches, score) for a candidate KPI row.

    ``score`` is the row's stored confidence boosted by year/canonical
    match strength so the best row wins on ties.
    """
    row_canon = (row.get("kpi_canonical") or "").lower()
    row_name  = (row.get("kpi_name") or "").lower()
    if not (row_canon in canonicals or row_name in canonicals):
        # Allow looser matching against canonical name substring — handles
        # "ebitda margin" rows when the user typed just "ebitda".
        if not any(c in row_name or c in row_canon for c in canonicals):
            return False, 0.0

    base = float(row.get("confidence", 0.0))
    score = base
    if years:
        rrow_year = (row.get("year") or "").upper().replace(" ", "")
        if rrow_year and any(y in rrow_year or rrow_year in y for y in years):
            score += 0.15  # year match adds confidence
        else:
            score -= 0.10  # year mismatch — still allow but penalise
    return True, max(0.0, min(score, 1.0))


# ── Public API ───────────────────────────────────────────────────────────────


def lookup(
    query: str,
    *,
    kpis_dir: str = "kpi_engine/output",
    min_confidence: float = 0.70,
) -> KPIHit | None:
    """Return the best KPI row matching the query, or None.

    Args:
        query:          User's natural-language query.
        kpis_dir:       Root of the kpi_engine output (default
                        ``kpi_engine/output``).
        min_confidence: Discard rows below this score *after* year boost.
    """
    if not looks_like_kpi_query(query):
        return None

    rows = _load_kpi_rows(kpis_dir)
    if not rows:
        return None

    canonicals = _query_canonicals(query)
    if not canonicals:
        return None
    years = _query_years(query)

    best: dict[str, Any] | None = None
    best_score = 0.0
    for row in rows:
        ok, score = _row_matches(row, canonicals, years)
        if not ok or score < min_confidence:
            continue
        if score > best_score:
            best = row
            best_score = score

    if best is None:
        return None

    hit = KPIHit({
        "kpi_name":      best.get("kpi_name", ""),
        "kpi_canonical": best.get("kpi_canonical", ""),
        "value_raw":     best.get("value_raw", ""),
        "value":         best.get("value"),
        "unit":          best.get("unit", ""),
        "year":          best.get("year"),
        "page":          int(best.get("page", 0)),
        "confidence":    round(best_score, 4),
        "source_type":   best.get("source_type", "table"),
    })
    return hit


def lookup_multi(
    query: str,
    *,
    kpis_dir: str = "kpi_engine/output",
    min_confidence: float = 0.70,
    max_hits: int = 5,
) -> list[KPIHit]:
    """Return the top-N KPI rows matching the query (for "list all years" queries)."""
    if not looks_like_kpi_query(query):
        return []
    rows = _load_kpi_rows(kpis_dir)
    if not rows:
        return []
    canonicals = _query_canonicals(query)
    if not canonicals:
        return []
    years = _query_years(query)

    scored: list[tuple[float, dict[str, Any]]] = []
    for row in rows:
        ok, score = _row_matches(row, canonicals, years)
        if ok and score >= min_confidence:
            scored.append((score, row))
    scored.sort(key=lambda x: x[0], reverse=True)

    out: list[KPIHit] = []
    for score, row in scored[:max_hits]:
        out.append(KPIHit({
            "kpi_name":      row.get("kpi_name", ""),
            "kpi_canonical": row.get("kpi_canonical", ""),
            "value_raw":     row.get("value_raw", ""),
            "value":         row.get("value"),
            "unit":          row.get("unit", ""),
            "year":          row.get("year"),
            "page":          int(row.get("page", 0)),
            "confidence":    round(score, 4),
            "source_type":   row.get("source_type", "table"),
        }))
    return out
