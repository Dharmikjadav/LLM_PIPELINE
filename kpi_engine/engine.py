"""Orchestrator — load inputs, run extractors, dedupe, write JSON.

Public API: ``extract_kpis(...)``. Used by ``run_extractor.py`` (CLI) and
intended to be called from ``run_pipeline.py`` as a new stage.

Inputs (read-only):
    pages_dir   — pdf_parser output      (dir containing ``json/page_NNN.json``)
    tables_dir  — table_engine output    (dir containing ``json/tbl_pNNN_*.json``)
    tree_path   — tree_index.json (optional, for section-name lookup)

Outputs (written):
    output_dir/json/all_kpis.json
    output_dir/json/by_page/p_<NNN>.json   (one file per page that has KPIs)
    output_dir/summary.json                (counts per category + per source_type)
"""

from __future__ import annotations

import glob
import json
import os
from collections import Counter
from typing import Any, Iterable

from kpi_engine import config
from kpi_engine.cache import build_cache
from kpi_engine.extractors.table_extractor import extract_from_tables
from kpi_engine.extractors.text_extractor import extract_from_text
from kpi_engine.models.kpi import KPIRow
from kpi_engine.page_summaries import build_page_summaries


# ── Input loaders ────────────────────────────────────────────────────────────

def _load_pages(pages_dir: str) -> dict[int, dict[str, Any]]:
    """Return ``{page_number: page_dict}`` from pdf_parser output."""
    out: dict[int, dict[str, Any]] = {}
    # Per-page files first.
    for path in sorted(glob.glob(os.path.join(pages_dir, "json", "page_*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            pn = int(d.get("page_number") or 0)
            if pn > 0:
                out[pn] = d
        except Exception:
            continue
    if out:
        return out
    # Fallback to all_pages.json.
    combined = os.path.join(pages_dir, "json", "all_pages.json")
    if os.path.exists(combined):
        try:
            with open(combined, encoding="utf-8") as f:
                data = json.load(f)
            pages = data.get("pages", data) if isinstance(data, dict) else data
            for p in pages:
                pn = int(p.get("page_number") or 0)
                if pn > 0:
                    out[pn] = p
        except Exception:
            pass
    return out


def _load_tables(tables_dir: str) -> list[dict[str, Any]]:
    """Return all tables from table_engine output."""
    out: list[dict[str, Any]] = []
    for path in sorted(glob.glob(os.path.join(tables_dir, "json", "tbl_p*_*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                out.append(json.load(f))
        except Exception:
            continue
    if out:
        return out
    combined = os.path.join(tables_dir, "json", "all_tables.json")
    if os.path.exists(combined):
        try:
            with open(combined, encoding="utf-8") as f:
                data = json.load(f)
            return list(data.get("tables", []))
        except Exception:
            pass
    return out


def _load_section_map(tree_path: str | None) -> dict[int, str]:
    """Return ``{page_number: nearest_node_title}`` from tree_index.json.

    Falls open: returns ``{}`` if tree_index.json is missing or malformed.
    """
    if not tree_path or not os.path.exists(tree_path):
        return {}
    try:
        with open(tree_path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return {}

    section: dict[int, str] = {}

    def walk(nodes: Iterable[dict[str, Any]]) -> None:
        for n in nodes or []:
            title = str(n.get("title") or "").strip()
            sp = int(n.get("start_page") or 0)
            ep = int(n.get("end_page") or sp)
            if title and sp > 0:
                for p in range(sp, ep + 1):
                    section.setdefault(p, title)
            walk(n.get("children") or [])

    walk(data.get("children") or [])
    return section


# ── Reconciliation: collapse near-duplicates, surface real conflicts ────────

# Two values for the same (doc, page, canonical, year, quarter) are treated
# as "the same number expressed differently" when they agree within 5 %
# relative tolerance. Wider gaps are real conflicts and stay separate.
RECONCILE_TOLERANCE = 0.05


def _reconcile(rows: list[KPIRow]) -> tuple[list[KPIRow], dict[str, int]]:
    """Collapse same-period same-metric near-duplicates across sources.

    Many real reports state the same KPI in BOTH a summary table AND a
    prose paragraph; both extractors fire and the dedupe step (which
    keys on ``value``) keeps both rows because their numeric forms
    differ slightly (rounding, unit mismatch, currency formatting).
    This pass groups by ``(doc, page, kpi_canonical, year, quarter)``
    and:

      • when every value is within ``RECONCILE_TOLERANCE`` of the max,
        keeps the highest-confidence row (table > prose > chart by
        construction of the source confidences);
      • when values disagree by more than tolerance, keeps every row —
        these are real conflicts that downstream KPI lookup needs to
        see, but we record the count so callers can decide whether to
        run --kpi-llm-review.

    Returns the reconciled row list AND a stats dict for the summary.
    """
    by_key: dict[tuple, list[KPIRow]] = {}
    for r in rows:
        key = (
            r.doc_id, r.page, r.kpi_canonical,
            r.year or "", r.period_quarter or 0,
        )
        by_key.setdefault(key, []).append(r)

    out: list[KPIRow] = []
    near_dup_collapsed = 0
    real_conflicts = 0

    for group in by_key.values():
        if len(group) <= 1:
            out.extend(group)
            continue

        # Drop members with no parsed value first — they can't be reconciled.
        with_val = [r for r in group if r.value is not None]
        without_val = [r for r in group if r.value is None]

        if not with_val:
            out.extend(group)
            continue

        # Pick the reference value (highest absolute) and check tolerance.
        ref = max((abs(r.value) for r in with_val), default=0.0)
        if ref == 0.0:
            # All zero — collapse to highest-confidence.
            best = max(with_val, key=lambda r: r.confidence)
            out.append(best)
            out.extend(without_val)
            near_dup_collapsed += len(with_val) - 1
            continue

        in_tolerance = [
            r for r in with_val
            if abs(abs(r.value) - ref) / ref <= RECONCILE_TOLERANCE
        ]

        if len(in_tolerance) == len(with_val):
            # Everyone agrees → keep the best.
            best = max(with_val, key=lambda r: r.confidence)
            out.append(best)
            near_dup_collapsed += len(with_val) - 1
        else:
            # Real conflict — keep all; downstream consumer decides.
            out.extend(with_val)
            real_conflicts += 1

        out.extend(without_val)

    return out, {
        "groups_inspected": len(by_key),
        "near_dup_collapsed": near_dup_collapsed,
        "real_conflicts": real_conflicts,
    }


# ── Dedupe ───────────────────────────────────────────────────────────────────

def _dedupe(rows: list[KPIRow]) -> list[KPIRow]:
    """Keep the best row per (doc, page, kpi, year, quarter, value).

    Adding ``period_quarter`` to the key keeps Q3FY24 EPS distinct from
    Q4FY24 EPS — same year, same value-bucket would otherwise collapse.

    Tie-break order on equal keys:
      1. higher confidence wins
      2. consolidated wins over standalone (matches industry convention
         for cross-document comparison)
      3. existing entry wins (stability)
    """
    def _better(new: KPIRow, prev: KPIRow) -> bool:
        if new.confidence != prev.confidence:
            return new.confidence > prev.confidence
        # Same confidence: prefer consolidated. None < False < True so
        # treat (cons=True, prev=None) as a clear win.
        new_pref  = 1 if new.is_consolidated  else (0 if new.is_consolidated  is None else -1)
        prev_pref = 1 if prev.is_consolidated else (0 if prev.is_consolidated is None else -1)
        return new_pref > prev_pref

    best: dict[tuple, KPIRow] = {}
    for r in rows:
        key = (r.doc_id, r.page, r.kpi_canonical,
               r.year or "", r.period_quarter or 0,
               round(r.value or 0, 4))
        prev = best.get(key)
        if prev is None or _better(r, prev):
            best[key] = r
    return list(best.values())


# ── Output writers ───────────────────────────────────────────────────────────

def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _write_outputs(rows: list[KPIRow], output_dir: str) -> dict[str, Any]:
    json_dir   = os.path.join(output_dir, "json")
    by_page_dir = os.path.join(json_dir, "by_page")

    all_kpis_path = os.path.join(json_dir, "all_kpis.json")
    summary_path  = os.path.join(output_dir, "summary.json")

    rows_by_page: dict[int, list[KPIRow]] = {}
    for r in rows:
        rows_by_page.setdefault(r.page, []).append(r)

    _write_json(all_kpis_path, [r.to_dict() for r in rows])

    # Wipe the by-page dir's file listing for this run by overwriting only
    # files we have data for; we don't delete stale files because callers
    # might run partial extractions.
    for page, page_rows in rows_by_page.items():
        path = os.path.join(by_page_dir, f"p_{page:03d}.json")
        _write_json(path, [r.to_dict() for r in page_rows])

    cat_counts  = Counter(r.category for r in rows)
    src_counts  = Counter(r.source_type for r in rows)
    kpi_counts  = Counter(r.kpi_canonical for r in rows)
    year_counts = Counter(r.year or "?" for r in rows)

    summary = {
        "total_rows":       len(rows),
        "pages_with_kpis":  len(rows_by_page),
        "by_category":      dict(cat_counts),
        "by_source_type":   dict(src_counts),
        "by_canonical":     dict(kpi_counts),
        "by_year":          dict(year_counts),
    }
    _write_json(summary_path, summary)
    return summary


# ── Public entry point ───────────────────────────────────────────────────────

def extract_kpis(
    pages_dir:  str = config.DEFAULT_PAGES_DIR,
    tables_dir: str = config.DEFAULT_TABLES_DIR,
    output_dir: str = config.DEFAULT_OUTPUT_DIR,
    tree_path:  str | None = config.DEFAULT_TREE_PATH,
    doc_id:     str = "doc",
    verbose:    bool = False,
    *,
    llm_review:           bool = False,
    llm_review_threshold: float = 0.70,
    llm_review_model:     str = "qwen2.5:3b",
    llm_review_host:      str = "http://localhost:11434",
    mongo_uri:            str | None = None,
    mongo_db:             str | None = None,
) -> dict[str, Any]:
    """Run extraction over the given inputs; write outputs; return summary.

    All file I/O is best-effort: missing inputs simply yield fewer KPIs.
    """
    pages   = _load_pages(pages_dir)
    tables  = _load_tables(tables_dir)
    section = _load_section_map(tree_path)

    if verbose:
        print(f"[kpi_engine] pages={len(pages)}  tables={len(tables)}  "
              f"sections_known={len(section)}")

    raw_rows: list[KPIRow] = []

    # ── Tables ──
    raw_rows.extend(extract_from_tables(tables, doc_id=doc_id,
                                        section_for_page=section))

    # ── Prose ──
    for page_num, pdata in pages.items():
        text = (pdata.get("raw_text") or pdata.get("text") or "").strip()
        if not text:
            continue
        sec = section.get(page_num)
        raw_rows.extend(extract_from_text(
            page_text=text,
            doc_id=doc_id,
            page=page_num,
            section=sec,
        ))

    # ── Filter → reconcile → dedupe ──
    # Filter removes rows that fell below the per-source confidence floor
    # (lib hits, malformed prose). Reconcile collapses near-duplicate
    # extractions of the same KPI from table+prose for the same period,
    # leaving real value conflicts visible. Dedupe is a safety net for
    # any survivors with the same value-bucket key.
    rows = [r for r in raw_rows if r.confidence >= config.MIN_CONFIDENCE]
    rows, reconcile_stats = _reconcile(rows)
    rows = _dedupe(rows)

    # Optional LLM review of low-confidence prose rows. Confirms / corrects /
    # rejects each. Off by default — costs one LLM call per eligible row.
    review_stats: dict[str, int] = {}
    if llm_review:
        from kpi_engine.llm_review import review_rows  # noqa: PLC0415
        rows, review_stats = review_rows(
            rows,
            threshold=llm_review_threshold,
            model=llm_review_model,
            host=llm_review_host,
            verbose=verbose,
        )

    rows.sort(key=lambda r: (r.page, r.kpi_canonical, r.year or ""))

    summary = _write_outputs(rows, output_dir)
    summary["reconciliation"] = reconcile_stats
    if review_stats:
        summary["llm_review"] = review_stats

    # Optional: ALSO upsert into the typed Mongo ``kpis`` collection.
    # The on-disk JSON is still authoritative — Mongo here is a query
    # acceleration layer for cross-doc aggregations. Failures are
    # non-fatal so a Mongo outage doesn't block extraction.
    if mongo_uri or mongo_db:
        try:
            from lib.mongo_typed import (  # noqa: PLC0415
                ensure_ready, get_db, upsert_kpis,
            )
            db = get_db(uri=mongo_uri, db_name=mongo_db)
            ensure_ready(db)
            n = upsert_kpis(db, doc_id, [r.to_dict() for r in rows])
            summary["mongo_upsert"] = {"collection": "kpis",
                                       "rows_attempted": n}
            if verbose:
                print(f"[kpi_engine] upserted {n} KPI row(s) into Mongo "
                      f"({mongo_uri or 'env'}:{mongo_db or 'env'}/kpis)")
        except Exception as exc:
            import warnings as _w  # noqa: PLC0415
            _w.warn(f"[kpi_engine] Mongo upsert failed: {exc}")
            summary["mongo_upsert"] = {"error": str(exc)}

    # ── Phase 5: build cache + per-page summaries ──
    # Both are best-effort wrappers around already-validated rows; failures
    # are logged but don't fail the extraction (the canonical store is
    # all_kpis.json which is already on disk by this point).
    rows_dicts = [r.to_dict() for r in rows]
    try:
        cache_summary = build_cache(rows_dicts, output_dir)
        summary["cache"] = {
            "years":      sorted(cache_summary["by_year"].keys()),
            "canonicals": sorted(cache_summary["by_canonical"].keys()),
            "categories": sorted(cache_summary["by_category"].keys()),
            "page_files": cache_summary["by_page_files"],
        }
    except Exception as exc:
        import warnings
        warnings.warn(f"[kpi_engine] cache build failed: {exc}")

    try:
        page_summaries = build_page_summaries(rows_dicts, output_dir)
        summary["page_summaries"] = len(page_summaries)
    except Exception as exc:
        import warnings
        warnings.warn(f"[kpi_engine] page summaries failed: {exc}")

    if verbose:
        cats = ", ".join(f"{k}={v}" for k, v in sorted(summary["by_category"].items()))
        print(f"[kpi_engine] wrote {summary['total_rows']} KPI row(s) "
              f"across {summary['pages_with_kpis']} page(s)  ({cats})")
        if "cache" in summary:
            c = summary["cache"]
            print(f"[kpi_engine] cache: {len(c['years'])} year(s), "
                  f"{len(c['canonicals'])} KPI(s), {len(c['categories'])} "
                  f"category(s), {c['page_files']} page file(s)")
        if "page_summaries" in summary:
            print(f"[kpi_engine] page summaries: {summary['page_summaries']} "
                  f"page(s) with at least one KPI")

    return summary
