"""Pass A — Discovery.

Scan every unified-page JSON for mentions of the sector's KPI labels,
aliases, and synonyms. The output is a flat list of *candidates*: each
candidate marks where on which page a KPI is talked about, but it does
NOT compute the value. Pass B (the rule-first extractor in step 6 and
the LLM fallback in step 7) consumes these candidates and produces the
actual ``KPIRow`` objects.

Why split discovery from extraction
───────────────────────────────────
Sector-aware KPI extraction has 99 sector slugs across 9 active
sectors plus 5 universal — about 21 KPIs per document. Running every
extraction rule against every page would re-scan the document 21
times. Discovery scans once per page, produces a small candidate list,
and lets each rule-first / LLM extractor focus on the few pages where
its KPI is mentioned. This is the same gating pattern the rest of the
pipeline uses (the page classifier gates table_engine; visual_density
gates vision_engine).

Inputs
──────
*  ``<unified_dir>/page_NNN.json`` — produced by stage 6
   ``pipeline.page_merger.merge_all_pages``. Shape::

       {
         "page": int,
         "headings": list[str],
         "text": str,
         "ocr_text": str,
         "tables": [{"title": str, "headers": [...], "cells": [...], ...}],
         "images": [...],
         "source": str
       }

*  ``<pages_dir>/company.json`` — produced by stage 1.5
   ``run_pipeline._classify_company``. ``{company_id, sector, ...}``
   or ``null``. When ``null`` the discovery falls back to scanning every
   active sector's templates (so we still produce candidates for QA
   even if the company isn't in the seed list).

Outputs
───────
*  ``<output_dir>/json/discovered_kpis.json`` — flat list, one entry
   per ``(kpi_key, page, where, match_term)``.

   Entry shape::

       {
         "kpi_key":          "rnd_pct_revenue",
         "sector":           "formulations",
         "page":             42,
         "where":            "text",          # text|heading|ocr|table_title|row_label|column_header
         "match_term":       "R&D as % of revenue",
         "match_type":       "alias",         # label|alias|synonym
         "snippet":          "... R&D as % of revenue stood at 7.5% ...",
         "confidence_hint":  0.85
       }

*  ``<output_dir>/summary_discovered.json`` — counts per kpi_key /
   per sector / per page; useful for quick auditing.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from lib.kpi_templates import (
    JsonKpiTemplateStore,
    KpiTemplate,
    known_sectors,
)

# ── Tunables ─────────────────────────────────────────────────────────────────

# Confidence assigned by match type. Pass B re-derives a real confidence;
# this is only a discovery-time hint used to rank candidates.
_CONF_LABEL = 0.95
_CONF_ALIAS = 0.85
_CONF_SYNONYM = 0.65

# Maximum candidates retained per ``(kpi_key, page)`` pair. Keeps the
# output file small without losing structural signal.
_MAX_PER_KPI_PAGE = 5

# Width of the surrounding text included in the ``snippet`` field.
_DEFAULT_SNIPPET_CHARS = 160

# Minimum alias length we'll match — single characters and 2-char tokens
# would generate noise.
_MIN_TERM_LEN = 3


# ── Helpers ──────────────────────────────────────────────────────────────────


def _norm_ws(s: str) -> str:
    return " ".join(s.split())


def _make_snippet(haystack: str, start: int, end: int, *, width: int) -> str:
    """Return a ``±width/2`` window centred on the match, whitespace-collapsed."""
    half = max(20, width // 2)
    a = max(0, start - half)
    b = min(len(haystack), end + half)
    chunk = _norm_ws(haystack[a:b])
    if a > 0:
        chunk = "… " + chunk
    if b < len(haystack):
        chunk = chunk + " …"
    return chunk


@dataclass(frozen=True)
class _Term:
    """One searchable surface form for a KPI."""

    kpi_key: str
    sector: str
    text: str          # the surface form itself
    match_type: str    # "label" | "alias" | "synonym"
    confidence_hint: float


def _build_terms(templates: Iterable[KpiTemplate]) -> list[_Term]:
    """Flatten a template list into one searchable list of terms.

    Aliases are sorted longest-first within each KPI so the masking step
    (in :func:`_scan_text`) doesn't double-count shorter aliases that
    are substrings of longer ones.
    """
    terms: list[_Term] = []
    for t in templates:
        # Label first (most authoritative).
        if t.label and len(t.label) >= _MIN_TERM_LEN:
            terms.append(_Term(
                kpi_key=t.kpi_key, sector=t.sector,
                text=t.label, match_type="label",
                confidence_hint=_CONF_LABEL,
            ))
        for a in t.aliases:
            if a and len(a) >= _MIN_TERM_LEN:
                terms.append(_Term(
                    kpi_key=t.kpi_key, sector=t.sector,
                    text=a, match_type="alias",
                    confidence_hint=_CONF_ALIAS,
                ))
        for s in t.synonyms:
            if s and len(s) >= _MIN_TERM_LEN:
                terms.append(_Term(
                    kpi_key=t.kpi_key, sector=t.sector,
                    text=s, match_type="synonym",
                    confidence_hint=_CONF_SYNONYM,
                ))
    # Stable order: longer terms first so the mask-out preferentially
    # consumes specific matches before generic shorter ones.
    terms.sort(key=lambda t: (-len(t.text), t.kpi_key, t.match_type))
    return terms


def _scan_text(
    haystack: str,
    terms: list[_Term],
    *,
    where: str,
    page_num: int,
    snippet_chars: int,
) -> list[dict[str, Any]]:
    """Scan one text blob. Returns one candidate dict per match.

    Lower-cases haystack and term separately for matching, but the
    snippet is taken from the ORIGINAL haystack so the user sees the
    real casing from the report.
    """
    if not haystack or not haystack.strip():
        return []

    lower = haystack.lower()
    # ``mask`` mirrors ``lower`` but replaces matched spans with spaces so
    # that a shorter substring of an already-counted longer alias is not
    # double-matched.
    mask = list(lower)

    out: list[dict[str, Any]] = []
    for term in terms:
        needle = term.text.lower()
        nlen = len(needle)
        if nlen < _MIN_TERM_LEN:
            continue
        start = 0
        while True:
            idx = "".join(mask).find(needle, start)
            if idx < 0:
                break
            out.append({
                "kpi_key":         term.kpi_key,
                "sector":          term.sector,
                "page":            page_num,
                "where":           where,
                "match_term":      term.text,
                "match_type":      term.match_type,
                "snippet":         _make_snippet(haystack, idx, idx + nlen,
                                                 width=snippet_chars),
                "confidence_hint": term.confidence_hint,
            })
            # Mask the matched span.
            for k in range(idx, idx + nlen):
                mask[k] = " "
            start = idx + nlen
    return out


def _scan_table(
    table: dict[str, Any],
    terms: list[_Term],
    page_num: int,
    *,
    snippet_chars: int,
) -> list[dict[str, Any]]:
    """Scan a serialised :class:`ExtractedTable` for KPI mentions.

    Targets:
        * ``title``                                — table caption.
        * ``headers``                              — column headers.
        * ``cells[*].row_label`` and ``column_header`` — per-cell labels.
    """
    matches: list[dict[str, Any]] = []

    title = str(table.get("title") or "")
    if title:
        matches.extend(
            _scan_text(title, terms, where="table_title", page_num=page_num,
                       snippet_chars=snippet_chars)
        )

    headers = table.get("headers") or []
    if headers:
        matches.extend(
            _scan_text(" | ".join(str(h) for h in headers), terms,
                       where="column_header", page_num=page_num,
                       snippet_chars=snippet_chars)
        )

    # Row labels (from cells_builder output) — much more reliable than
    # raw rows because cleaning has already aligned them with headers.
    cells = table.get("cells") or []
    seen_row_labels: set[str] = set()
    for cell in cells:
        rl = str((cell or {}).get("row_label") or "").strip()
        if rl and rl not in seen_row_labels:
            seen_row_labels.add(rl)
            matches.extend(
                _scan_text(rl, terms, where="row_label", page_num=page_num,
                           snippet_chars=snippet_chars)
            )
    return matches


def _cap_per_kpi_page(
    candidates: list[dict[str, Any]],
    *,
    cap: int,
) -> list[dict[str, Any]]:
    """Keep at most ``cap`` candidates per (kpi_key, page).

    Sort candidates within the bucket by ``confidence_hint`` desc, then
    by a fixed ``where`` priority so the most informative match wins
    when the cap is hit.
    """
    where_priority = {
        "table_title":   0,
        "row_label":     1,
        "column_header": 2,
        "heading":       3,
        "text":          4,
        "ocr":           5,
    }
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        buckets[(c["kpi_key"], c["page"])].append(c)
    out: list[dict[str, Any]] = []
    for key in sorted(buckets):
        bucket = buckets[key]
        bucket.sort(key=lambda x: (
            -x["confidence_hint"],
            where_priority.get(x["where"], 99),
            x["match_type"],
            x["match_term"],
        ))
        out.extend(bucket[:cap])
    return out


# ── Public API ───────────────────────────────────────────────────────────────


def _resolve_sector(
    pages_dir: str | os.PathLike[str],
    *,
    sector_override: str | None,
    company_path: str | os.PathLike[str] | None = None,
) -> str | None:
    """Decide which sector to use for the discovery scan.

    Priority:
      1. Explicit ``sector_override``.
      2. ``<pages_dir>/company.json`` → ``.sector`` field.
      3. ``None`` (caller falls back to scanning every active sector).
    """
    if sector_override:
        return sector_override
    cpath = Path(company_path) if company_path else Path(pages_dir) / "company.json"
    if cpath.is_file():
        try:
            with cpath.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                sector = data.get("sector")
                if isinstance(sector, str) and sector:
                    return sector
        except Exception:  # noqa: BLE001 — best effort
            return None
    return None


def _terms_for(
    sector: str | None,
    *,
    templates_dir: str | os.PathLike[str] | None = None,
) -> list[_Term]:
    """Load template terms for ``sector`` (or every active sector when ``None``)."""
    store = JsonKpiTemplateStore(templates_dir)
    if sector is None or sector == "non_pharma":
        # Scan every active sector — slower but safe when classification
        # didn't return a sector. Universal KPIs are deduplicated by the
        # ``set`` of (kpi_key, sector, surface_text).
        all_templates: list[KpiTemplate] = []
        seen: set[tuple[str, str, str]] = set()
        for s in known_sectors(include_universal=True):
            for k in store._load_one(s):
                key = (k.sector, k.kpi_key, k.label)
                if key in seen:
                    continue
                seen.add(key)
                all_templates.append(k)
        return _build_terms(all_templates)
    return _build_terms(store.for_sector(sector))


def discover_kpis(
    *,
    unified_dir: str | os.PathLike[str],
    pages_dir: str | os.PathLike[str] | None = None,
    sector: str | None = None,
    templates_dir: str | os.PathLike[str] | None = None,
    snippet_chars: int = _DEFAULT_SNIPPET_CHARS,
    cap_per_kpi_page: int = _MAX_PER_KPI_PAGE,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run the discovery scan and return the result.

    The result is a dict ``{"sector": str|None, "candidates": [...],
    "summary": {...}}`` so callers can persist it directly.

    Args:
        unified_dir:        ``<output>/unified`` produced by stage 6.
        pages_dir:          ``<output>`` (parent of ``unified/``). Used to
                            locate ``company.json``. Defaults to the
                            parent of ``unified_dir``.
        sector:             Override; skips ``company.json`` lookup.
        templates_dir:      Override for ``config/kpi_templates``.
        snippet_chars:      Width of the snippet window.
        cap_per_kpi_page:   Max candidates retained per ``(kpi_key, page)``.
        verbose:            Print per-page progress.
    """
    unified_path = Path(unified_dir)
    if not unified_path.is_dir():
        raise FileNotFoundError(f"unified_dir does not exist: {unified_dir}")
    pages_path = Path(pages_dir) if pages_dir else unified_path.parent

    chosen_sector = _resolve_sector(pages_path, sector_override=sector)
    terms = _terms_for(chosen_sector, templates_dir=templates_dir)
    if verbose:
        if chosen_sector:
            print(f"[discovery] sector={chosen_sector}, "
                  f"{len({t.kpi_key for t in terms})} KPI(s), "
                  f"{len(terms)} surface terms")
        else:
            print(f"[discovery] sector unset — scanning every active sector "
                  f"({len({t.kpi_key for t in terms})} KPIs, "
                  f"{len(terms)} surface terms)")

    candidates: list[dict[str, Any]] = []
    page_files = sorted(unified_path.glob("page_*.json"))
    if verbose:
        print(f"[discovery] {len(page_files)} unified page(s) under {unified_path}")

    for pf in page_files:
        try:
            with pf.open("r", encoding="utf-8") as fh:
                page = json.load(fh)
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"  skipped {pf.name}: {exc}")
            continue
        page_num = int(page.get("page") or 0)
        if not page_num:
            continue

        # Headings — joined into one blob.
        headings = page.get("headings") or []
        if headings:
            candidates.extend(_scan_text(
                " | ".join(str(h) for h in headings),
                terms, where="heading", page_num=page_num,
                snippet_chars=snippet_chars,
            ))

        # Body text.
        text = str(page.get("text") or "")
        if text:
            candidates.extend(_scan_text(
                text, terms, where="text", page_num=page_num,
                snippet_chars=snippet_chars,
            ))

        # OCR text — dedupe against ``text`` to avoid double-counting when
        # OCR mirrored body text.
        ocr_text = str(page.get("ocr_text") or "")
        if ocr_text and ocr_text not in text:
            candidates.extend(_scan_text(
                ocr_text, terms, where="ocr", page_num=page_num,
                snippet_chars=snippet_chars,
            ))

        # Tables.
        for tbl in page.get("tables") or []:
            if isinstance(tbl, dict):
                candidates.extend(
                    _scan_table(tbl, terms, page_num,
                                snippet_chars=snippet_chars)
                )

    candidates = _cap_per_kpi_page(candidates, cap=cap_per_kpi_page)

    # Build a quick summary.
    by_kpi: dict[str, int] = defaultdict(int)
    by_where: dict[str, int] = defaultdict(int)
    pages_hit_per_kpi: dict[str, set[int]] = defaultdict(set)
    for c in candidates:
        by_kpi[c["kpi_key"]] += 1
        by_where[c["where"]] += 1
        pages_hit_per_kpi[c["kpi_key"]].add(c["page"])

    summary = {
        "sector":            chosen_sector,
        "kpi_count":         len({t.kpi_key for t in terms}),
        "candidate_count":   len(candidates),
        "by_kpi":            dict(sorted(by_kpi.items())),
        "by_where":          dict(sorted(by_where.items())),
        "pages_hit_per_kpi": {k: sorted(v) for k, v in pages_hit_per_kpi.items()},
    }
    if verbose:
        print(f"[discovery] {len(candidates)} candidate(s) across "
              f"{len(by_kpi)} KPI(s)")

    return {
        "sector":     chosen_sector,
        "candidates": candidates,
        "summary":    summary,
    }


def discover_and_save(
    *,
    unified_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    pages_dir: str | os.PathLike[str] | None = None,
    sector: str | None = None,
    templates_dir: str | os.PathLike[str] | None = None,
    snippet_chars: int = _DEFAULT_SNIPPET_CHARS,
    cap_per_kpi_page: int = _MAX_PER_KPI_PAGE,
    verbose: bool = False,
) -> tuple[Path, Path]:
    """Run discovery and persist ``discovered_kpis.json`` + ``summary_discovered.json``.

    Returns the two written paths in that order.
    """
    result = discover_kpis(
        unified_dir=unified_dir,
        pages_dir=pages_dir,
        sector=sector,
        templates_dir=templates_dir,
        snippet_chars=snippet_chars,
        cap_per_kpi_page=cap_per_kpi_page,
        verbose=verbose,
    )

    out_root = Path(output_dir)
    json_dir = out_root / "json"
    json_dir.mkdir(parents=True, exist_ok=True)

    candidates_path = json_dir / "discovered_kpis.json"
    summary_path    = out_root / "summary_discovered.json"

    with candidates_path.open("w", encoding="utf-8") as fh:
        json.dump({
            "sector":     result["sector"],
            "candidates": result["candidates"],
        }, fh, ensure_ascii=False, indent=2)
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(result["summary"], fh, ensure_ascii=False, indent=2)

    if verbose:
        print(f"[discovery] wrote {candidates_path}")
        print(f"[discovery] wrote {summary_path}")
    return candidates_path, summary_path
