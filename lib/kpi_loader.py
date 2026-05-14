"""Load and search the KPIs produced by ``kpi_engine``.

Phase 2 plumbing: query.py uses this to find relevant pre-extracted KPI rows
for a given query and feeds them to qa_engine as prepended evidence so the
LLM has clean structured numbers right at the top of the prompt.

Phase 3 adds numeric reasoning — ``compute_facts`` groups matches by
``(kpi_canonical, unit, currency)`` and emits pre-calculated facts (pct
change, YoY, CAGR) using the helpers in ``kpi_engine.reasoning``. The LLM
doesn't have to do arithmetic; it just cites.

Single-doc:
    kpis = load_kpis("kpi_engine/output")
    matches = search_kpis(kpis, keywords=["asia", "revenue", "growth"], year="2024")
    block = format_kpi_block(matches)
    facts = compute_facts(matches)
    facts_block = format_computed_facts(facts)

Corpus mode:
    kpis = load_kpis(<corpus>/<doc_id>/kpis)
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Iterable

from kpi_engine.reasoning import pct_change, cagr
from kpi_engine.page_summaries import load_page_summaries as _load_summaries_from_engine

# ── Loaders ──────────────────────────────────────────────────────────────────

def load_kpis(kpi_output_dir: str) -> list[dict[str, Any]]:
    """Read ``<dir>/json/all_kpis.json``. Returns ``[]`` if missing/malformed."""
    path = os.path.join(kpi_output_dir, "json", "all_kpis.json")
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    return data


# ── Scoring ──────────────────────────────────────────────────────────────────

# Words that signal a year-comparison query so the searcher gives year-tagged
# rows a strong boost even when the user didn't include a specific year.
_COMPARE_TOKENS = ("yoy", "year over year", "compare", "compared", "trend",
                   "growth", "vs", "versus", "from")


def _kpi_haystack(kpi: dict[str, Any]) -> str:
    """Concatenated lower-cased text fields used for keyword scoring."""
    parts = [
        str(kpi.get("kpi_canonical") or "").replace("_", " "),
        str(kpi.get("kpi_name") or ""),
        str(kpi.get("section") or ""),
        str(kpi.get("category") or ""),
        str(kpi.get("context") or ""),
    ]
    return " ".join(parts).lower()


def _score_kpi(
    kpi:      dict[str, Any],
    keywords: list[str],
    year:     str | None,
) -> float:
    """Return a non-negative relevance score for one KPI row.

    Components (additive):
      • keyword overlap with canonical / name / section / category / context
      • year exact-match bonus (+2.0)
      • base confidence from extractor (×0.5)

    Multi-token keywords ("fair value hedge") are matched as substrings, single
    tokens are matched as substrings too — KPI rows are short structured
    fields, so word-boundary precision isn't worth the complexity here.
    """
    haystack = _kpi_haystack(kpi)
    if not haystack:
        return 0.0

    score = 0.0
    matched = 0
    for kw in keywords:
        if not kw:
            continue
        kwl = kw.lower().strip()
        if len(kwl) < 3:
            continue
        if kwl in haystack:
            score += 1.0
            matched += 1

    # Previously: zero matches → 0.0, dropping the KPI even when year/category
    # matched perfectly. That meant "Asia revenue 2024" with a query parser
    # that emitted ["asia", "growth"] never surfaced the revenue row.
    # Soften: a matching year alone is a weak-but-real signal worth keeping
    # at a low score — the caller's top_k cap (12) prevents flooding.
    if matched == 0:
        if year and str(kpi.get("year") or "") == str(year):
            return 0.5 + float(kpi.get("confidence") or 0.0) * 0.25
        return 0.0

    if year and str(kpi.get("year") or "") == str(year):
        score += 2.0

    score += float(kpi.get("confidence") or 0.0) * 0.5
    return score


def search_kpis(
    kpis:     list[dict[str, Any]],
    keywords: list[str],
    year:     str | None = None,
    top_k:    int = 12,
) -> list[dict[str, Any]]:
    """Return the top-K matching KPI rows, highest-score first.

    Empty result (vs a low-quality result) is the signal for callers that
    no KPI evidence is available — they should fall through to normal
    tree+page-scanner retrieval rather than synthesize.
    """
    if not kpis or not keywords:
        return []
    scored: list[tuple[float, dict[str, Any]]] = []
    for kpi in kpis:
        s = _score_kpi(kpi, keywords, year)
        if s > 0:
            scored.append((s, kpi))
    scored.sort(key=lambda x: -x[0])
    return [kpi for _, kpi in scored[:top_k]]


# ── Formatting for prompt injection ──────────────────────────────────────────

def format_kpi_block(matches: list[dict[str, Any]]) -> str:
    """Render matches as a short, LLM-friendly text block.

    Format::

        === KPI QUICK REFERENCE (extracted from document) ===
        - Asia Revenue Growth (geographic) — 18.0% [year=2024, page=142, table]
        - EBITDA Margin (profitability) — 23.4% [year=2024, page=15, prose]
        ...
        === END KPI QUICK REFERENCE ===

    The block is meant to sit ABOVE the regular retrieved evidence so the
    model can lean on pre-extracted numeric facts before reading prose.
    """
    if not matches:
        return ""
    lines = ["=== KPI QUICK REFERENCE (extracted from document) ==="]
    for k in matches:
        name  = k.get("kpi_name") or k.get("kpi_canonical") or "?"
        cat   = k.get("category") or "?"
        raw   = k.get("value_raw") or "?"
        unit  = k.get("unit") or ""
        year  = k.get("year") or ""
        page  = k.get("page") or "?"
        src   = k.get("source_type") or "?"
        # The raw value already carries the unit/% in most cases; show it
        # verbatim and tack on year+page+source as bracketed metadata.
        meta_parts = []
        if year: meta_parts.append(f"year={year}")
        meta_parts.append(f"page={page}")
        meta_parts.append(src)
        meta = ", ".join(meta_parts)
        lines.append(f"- {name} ({cat}) — {raw} [{meta}]")
    lines.append("=== END KPI QUICK REFERENCE ===")
    return "\n".join(lines)


def kpi_pages(matches: Iterable[dict[str, Any]]) -> list[int]:
    """Return distinct page numbers covered by ``matches`` (preserving rank order)."""
    seen: set[int] = set()
    out: list[int] = []
    for k in matches:
        try:
            p = int(k.get("page") or 0)
        except (TypeError, ValueError):
            continue
        if p > 0 and p not in seen:
            seen.add(p)
            out.append(p)
    return out


# ── Phase 3: numeric reasoning over matched KPIs ─────────────────────────────

# When ANY of these tokens (or a year-comparison phrase like "2023 vs 2024")
# appears in the query, the reasoner is engaged. Without a trigger we skip
# computed facts to keep the prompt small for simple lookups.
_REASONING_TRIGGERS = (
    "compare", "compared", "vs", "versus", "trend",
    "growth from", "change from", "increase from", "decrease from",
    "yoy", "year over year", "year-on-year", "cagr",
    "between", "across years", "across fy", "across fiscal",
    "from fy", "to fy", "since fy",
)


def query_wants_reasoning(query: str | None) -> bool:
    """Cheap check: does the query phrasing call for computed numeric facts?"""
    if not query:
        return False
    q = query.lower()
    return any(tok in q for tok in _REASONING_TRIGGERS)


def _has_value_and_year(row: dict[str, Any]) -> bool:
    return (row.get("value") is not None
            and isinstance(row.get("value"), (int, float))
            and bool(row.get("year")))


def _format_value(value: float, unit: str | None, currency: str | None) -> str:
    """Render a normalised value back into a human string for fact output."""
    if unit == "percent":
        return f"{value:.2f}%"
    if currency:
        # Keep absolute units; analysts usually quote in millions/crores etc.
        # so we show a compact form for readability.
        if abs(value) >= 1e9:
            return f"{currency} {value / 1e9:.2f}B"
        if abs(value) >= 1e7:
            return f"{currency} {value / 1e7:.2f} crore"
        if abs(value) >= 1e6:
            return f"{currency} {value / 1e6:.2f}M"
        return f"{currency} {value:,.2f}"
    if abs(value) >= 1e6:
        return f"{value:,.0f}"
    return f"{value:g}"


def compute_facts(matches: list[dict[str, Any]]) -> list[str]:
    """Group matched KPIs by canonical+unit+currency, compute changes/CAGR.

    For each group with >= 2 distinct years, emits:
      • a pct_change line between the earliest and latest years
      • a CAGR line when the span is >= 2 years AND the start value is positive

    Returns a list of human-readable lines. Empty list when nothing useful
    can be computed.
    """
    if not matches:
        return []

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for m in matches:
        if not _has_value_and_year(m):
            continue
        key = (
            str(m.get("kpi_canonical") or ""),
            str(m.get("unit") or ""),
            str(m.get("currency") or ""),
        )
        groups[key].append(m)

    facts: list[str] = []

    for (canonical, unit, currency), rows in groups.items():
        if not canonical or len(rows) < 2:
            continue
        # Keep one row per year to avoid double-counting from prose+table
        # extracting the same number twice.
        by_year: dict[str, dict[str, Any]] = {}
        for r in rows:
            y = str(r["year"])
            prev = by_year.get(y)
            if prev is None or float(r.get("confidence") or 0) > float(prev.get("confidence") or 0):
                by_year[y] = r
        if len(by_year) < 2:
            continue

        ordered = sorted(by_year.items(), key=lambda kv: kv[0])
        first_year, first = ordered[0]
        last_year,  last  = ordered[-1]

        v_first = float(first["value"])
        v_last  = float(last["value"])

        change = pct_change(v_first, v_last)
        if change is None:
            continue

        kpi_label = canonical.replace("_", " ").title()
        first_s = _format_value(v_first, unit, currency or None)
        last_s  = _format_value(v_last,  unit, currency or None)

        facts.append(
            f"- {kpi_label}: {first_s} ({first_year}) -> {last_s} ({last_year}) "
            f"= {change:+.2f}% change "
            f"[source pages: {first.get('page')}, {last.get('page')}]"
        )

        try:
            yrs = int(last_year) - int(first_year)
        except (TypeError, ValueError):
            yrs = 0
        if yrs >= 2:
            c = cagr(v_first, v_last, yrs)
            if c is not None:
                facts.append(
                    f"  CAGR ({first_year}-{last_year}, {yrs} yrs): {c:+.2f}%"
                )

    return facts


def format_computed_facts(facts: list[str]) -> str:
    """Render computed facts as a clearly-labelled prompt block.

    The label "VERIFIED CALCULATIONS" is intentional — we want the LLM to
    treat these as ground-truth derived from extracted KPIs, not as
    suggestions to re-derive.
    """
    if not facts:
        return ""
    lines = ["=== VERIFIED CALCULATIONS (computed from extracted KPIs) ==="]
    lines.extend(facts)
    lines.append("=== END VERIFIED CALCULATIONS ===")
    return "\n".join(lines)


# ── Phase 4: cross-document KPI comparison ───────────────────────────────────

def format_multi_doc_kpi_block(
    per_doc_matches: dict[str, list[dict[str, Any]]],
) -> str:
    """Render per-doc KPI matches grouped by ``doc_id``.

    Format::

        === CROSS-DOCUMENT KPI QUICK REFERENCE ===

        [sun_pharma_ar_2024_25]
        - Revenue (profitability) — 153 [year=2024, page=30, table]
        - R And D (operational) — 4449 [year=2024, page=7, table]

        [cipla_ar_2024_25]
        - Revenue (profitability) — 132 [year=2024, page=22, table]
        - R And D (operational) — 2300 [year=2024, page=10, table]

        === END CROSS-DOCUMENT KPI QUICK REFERENCE ===
    """
    if not per_doc_matches:
        return ""
    lines = ["=== CROSS-DOCUMENT KPI QUICK REFERENCE ==="]
    for doc_id, matches in per_doc_matches.items():
        if not matches:
            continue
        lines.append("")
        lines.append(f"[{doc_id}]")
        for k in matches:
            name = k.get("kpi_name") or k.get("kpi_canonical") or "?"
            cat  = k.get("category") or "?"
            raw  = k.get("value_raw") or "?"
            year = k.get("year") or ""
            page = k.get("page") or "?"
            src  = k.get("source_type") or "?"
            meta = []
            if year: meta.append(f"year={year}")
            meta.append(f"page={page}")
            meta.append(src)
            lines.append(f"  - {name} ({cat}) — {raw} [{', '.join(meta)}]")
    lines.append("")
    lines.append("=== END CROSS-DOCUMENT KPI QUICK REFERENCE ===")
    return "\n".join(lines)


def compute_multi_doc_facts(
    per_doc_matches: dict[str, list[dict[str, Any]]],
) -> list[str]:
    """Pair-wise compare same KPI + same year across docs.

    Indexes by ``(canonical, year, unit, currency)``; for each key with at
    least two doc IDs, emits one fact per ordered pair (a, b) showing
    ``b`` relative to ``a``. Only compares rows that share the same unit
    and currency — mixing INR with USD silently is exactly the kind of
    cross-doc bug Phase 4 should avoid.
    """
    if not per_doc_matches:
        return []
    index: dict[tuple, dict[str, dict[str, Any]]] = defaultdict(dict)
    for doc_id, matches in per_doc_matches.items():
        for m in matches:
            if not _has_value_and_year(m):
                continue
            canonical = str(m.get("kpi_canonical") or "")
            unit      = str(m.get("unit") or "")
            currency  = str(m.get("currency") or "")
            year      = str(m.get("year") or "")
            if not canonical or not year:
                continue
            key = (canonical, year, unit, currency)
            # Keep highest-confidence row per (key, doc).
            prev = index[key].get(doc_id)
            if prev is None or float(m.get("confidence") or 0) > float(prev.get("confidence") or 0):
                index[key][doc_id] = m

    facts: list[str] = []
    for (canonical, year, unit, currency), doc_rows in index.items():
        if len(doc_rows) < 2:
            continue
        kpi_label = canonical.replace("_", " ").title()
        doc_ids = list(doc_rows.keys())
        for i in range(len(doc_ids)):
            for j in range(i + 1, len(doc_ids)):
                doc_a, doc_b = doc_ids[i], doc_ids[j]
                row_a, row_b = doc_rows[doc_a], doc_rows[doc_b]
                v_a = float(row_a["value"])
                v_b = float(row_b["value"])
                diff_pct = pct_change(v_a, v_b)
                if diff_pct is None:
                    continue
                v_a_s = _format_value(v_a, unit, currency or None)
                v_b_s = _format_value(v_b, unit, currency or None)
                facts.append(
                    f"- {kpi_label} ({year}): {doc_a} = {v_a_s} "
                    f"(p{row_a.get('page')}), "
                    f"{doc_b} = {v_b_s} (p{row_b.get('page')}) "
                    f"-> {doc_b} is {diff_pct:+.2f}% relative to {doc_a}"
                )
    return facts


def format_multi_doc_facts(facts: list[str]) -> str:
    """Render cross-doc facts as a labelled prompt block."""
    if not facts:
        return ""
    lines = ["=== CROSS-DOCUMENT VERIFIED CALCULATIONS ==="]
    lines.extend(facts)
    lines.append("=== END CROSS-DOCUMENT VERIFIED CALCULATIONS ===")
    return "\n".join(lines)


_COMPARISON_TRIGGERS = (
    # Direct comparison verbs / connectors.
    "compare", "compared", "vs ", " vs.", "versus",
    "side by side", "side-by-side",
    # Cross-corpus phrasing.
    "across companies", "between companies", "across the companies",
    "across docs", "across documents", "across firms", "across peers",
    "vs peers", "vs. peers", "versus peers", "amongst peers",
    "among peers", "peer comparison", "peer benchmark",
    # Ranking / superlative phrasing — the user is asking which doc
    # wins without saying "compare", but answering still requires
    # cross-doc aggregation against the KPI cache.
    " best ", " worst ", " top ", " bottom ", " highest ", " lowest ",
    " leader ", " leaders ", " leading ", " laggard ", " laggards ",
    " ranking ", " rank ", " ranked ", " rankings ",
    "which company", "which firm", "which doc", "which one",
    "who has the", "who had the",
    "outperform", "underperform",
)


def query_wants_cross_doc(query: str | None) -> bool:
    """True if the query phrasing implies cross-document comparison.

    Triggers on direct comparisons (``"compare X vs Y"``), peer phrasing
    (``"vs peers"``), AND superlative / ranking queries
    (``"which company had the best EPS growth?"``) — the latter often
    don't say "compare" but still need cross-doc aggregation.
    """
    if not query:
        return False
    q = " " + query.lower() + " "
    return any(t in q for t in _COMPARISON_TRIGGERS)


# ── Phase 5: per-page KPI snapshots ──────────────────────────────────────────

def load_page_summaries(kpi_output_dir: str) -> dict[int, str]:
    """Load ``<dir>/json/page_summaries.json`` produced by kpi_engine.

    Thin re-export of ``kpi_engine.page_summaries.load_page_summaries`` so
    callers in ``lib/`` and ``query.py`` only need one import surface for
    everything KPI-loader-shaped.
    """
    return _load_summaries_from_engine(kpi_output_dir)


def format_page_snapshots_block(
    summaries: dict[int, str],
    pages:     Iterable[int],
) -> str:
    """Render snapshot lines for each retrieved page that has a summary.

    Format::

        === PAGE KPI SNAPSHOTS ===
        Page 142: Asia Revenue Growth: 18% (2024); EBITDA Margin: 23% (2024)
        Page 143: Revenue: 5,100 cr (2024); PAT: 850 cr (2024)
        === END PAGE KPI SNAPSHOTS ===

    Pages that have no entry in ``summaries`` are silently skipped — the
    block is only emitted when at least one retrieved page has KPIs.
    Caller passes the de-duplicated retrieved page list (any iterable).
    """
    if not summaries:
        return ""
    seen: set[int] = set()
    lines: list[str] = []
    for p in pages:
        try:
            page = int(p)
        except (TypeError, ValueError):
            continue
        if page in seen:
            continue
        seen.add(page)
        line = summaries.get(page)
        if line:
            lines.append(f"Page {page}: {line}")
    if not lines:
        return ""
    return "\n".join(["=== PAGE KPI SNAPSHOTS ===", *lines,
                      "=== END PAGE KPI SNAPSHOTS ==="])
