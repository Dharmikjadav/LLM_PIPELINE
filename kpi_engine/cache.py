"""KPI cache — pre-bucketed indexes built during extraction.

Why
───
``all_kpis.json`` is the canonical store but it's a flat list. Cross-cutting
queries ("all 2024 profitability KPIs", "all KPIs on page 142") become O(N)
scans over the full row set. The cache pre-buckets the same data four ways:

    by_year/<YYYY>.json       e.g. by_year/2024.json
    by_canonical/<key>.json   e.g. by_canonical/revenue.json
    by_category/<cat>.json    e.g. by_category/profitability.json
    by_page/p_<NNN>.json      one file per page (mirrors all_kpis layout)

Each file is just a JSON array of the same row shape used elsewhere. Loading
is best-effort: callers should treat a missing file as "no rows for this
key" rather than an error.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any


def build_cache(rows: list[dict[str, Any]], output_dir: str) -> dict[str, Any]:
    """Write the four pre-bucketed indexes under ``<output_dir>/json/cache/``.

    Returns a small summary dict (counts per index) for logging.
    """
    by_year:      dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_canonical: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_category:  dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_page:      dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in rows:
        year = str(r.get("year") or "").strip()
        if year:
            by_year[year].append(r)
        canonical = str(r.get("kpi_canonical") or "").strip()
        if canonical:
            by_canonical[canonical].append(r)
        category = str(r.get("category") or "").strip()
        if category:
            by_category[category].append(r)
        try:
            page = int(r.get("page") or 0)
        except (TypeError, ValueError):
            page = 0
        if page > 0:
            by_page[f"p_{page:03d}"].append(r)

    cache_dir = os.path.join(output_dir, "json", "cache")
    _write_bucket(os.path.join(cache_dir, "by_year"),      by_year)
    _write_bucket(os.path.join(cache_dir, "by_canonical"), by_canonical)
    _write_bucket(os.path.join(cache_dir, "by_category"),  by_category)
    _write_bucket(os.path.join(cache_dir, "by_page"),      by_page)

    # Flat O(1) lookup index keyed by ``canonical|year|quarter|consolidated``.
    # When a query hits ROUTE_KPI we resolve directly here instead of
    # intersecting ``by_canonical`` and ``by_year`` at query time.
    flat_index = build_flat_index(rows)
    flat_path = os.path.join(output_dir, "json", "kpi_index.json")
    os.makedirs(os.path.dirname(flat_path), exist_ok=True)
    with open(flat_path, "w", encoding="utf-8") as f:
        json.dump(flat_index, f, indent=2, ensure_ascii=False, sort_keys=True)

    return {
        "by_year":      {k: len(v) for k, v in by_year.items()},
        "by_canonical": {k: len(v) for k, v in by_canonical.items()},
        "by_category": {k: len(v) for k, v in by_category.items()},
        "by_page_files": len(by_page),
        "flat_index_keys": len(flat_index),
    }


def build_flat_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Build a flat ``"canonical|year|quarter|cons" -> best_row`` index.

    Lookup keys are stable strings so the file round-trips through JSON
    without needing tuple-key shenanigans. ``year`` and ``quarter`` empty
    when not specified; ``cons`` is one of ``"true"`` / ``"false"`` /
    ``"na"``. When two rows produce the same key we keep the
    higher-confidence one (matches the dedupe priority rules in
    kpi_engine.engine._dedupe).
    """
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        canonical = str(r.get("kpi_canonical") or "").strip().lower()
        if not canonical:
            continue
        year = str(r.get("year") or "").strip()
        quarter = r.get("period_quarter")
        q_part = str(quarter) if quarter not in (None, "", 0) else ""
        cons_raw = r.get("is_consolidated")
        if cons_raw is True:
            cons = "true"
        elif cons_raw is False:
            cons = "false"
        else:
            cons = "na"
        key = f"{canonical}|{year}|{q_part}|{cons}"
        prev = out.get(key)
        if prev is None:
            out[key] = r
            continue
        # Prefer higher confidence on collision.
        try:
            if float(r.get("confidence") or 0.0) > float(prev.get("confidence") or 0.0):
                out[key] = r
        except (TypeError, ValueError):
            continue
    return out


def kpi_index_lookup(
    output_dir: str,
    canonical: str,
    year: str = "",
    quarter: int | str | None = None,
    is_consolidated: bool | None = None,
) -> dict[str, Any] | None:
    """O(1) lookup against ``<output_dir>/json/kpi_index.json``.

    The ``year`` argument can be any free-form period string ("FY23",
    "2023", "FY 2022-23") — it is canonicalised via
    ``lib.finance_aliases.canonicalize_period`` so writes (always 4-digit
    years) and reads agree.

    Returns the row dict or None. Falls back to None when the index file
    does not exist, allowing callers to gracefully degrade to a scan over
    ``all_kpis.json`` for old extractions that pre-date the flat index.
    """
    path = os.path.join(output_dir, "json", "kpi_index.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    canonical = str(canonical or "").strip().lower()
    # Canonicalise the period — accept "FY23", "Q4 FY24", "2023".
    from lib.finance_aliases import canonicalize_period  # noqa: PLC0415
    year_in = str(year or "").strip()
    if year_in:
        canon_year, canon_q = canonicalize_period(year_in)
        if canon_year:
            year_in = canon_year
        if canon_q is not None and quarter in (None, "", 0):
            quarter = canon_q
    if quarter in (None, "", 0):
        q_part = ""
    else:
        q_part = str(quarter)
    if is_consolidated is True:
        cons = "true"
    elif is_consolidated is False:
        cons = "false"
    else:
        cons = "na"
    key = f"{canonical}|{year_in}|{q_part}|{cons}"
    hit = data.get(key)
    if hit is not None:
        return hit
    # Consolidation-blind fallback: queries that don't specify standalone vs
    # consolidated still resolve when the row carries the explicit flag
    # (and vice versa). Prefer consolidated > standalone when both exist —
    # matches the dedupe priority in kpi_engine.engine._dedupe.
    if cons == "na":
        for alt in ("true", "false"):
            hit = data.get(f"{canonical}|{year_in}|{q_part}|{alt}")
            if hit is not None:
                return hit
    else:
        hit = data.get(f"{canonical}|{year_in}|{q_part}|na")
        if hit is not None:
            return hit
    return None


def _write_bucket(dir_path: str, data: dict[str, list[dict[str, Any]]]) -> None:
    """Write each key→rows pair as a separate ``<key>.json`` under ``dir_path``."""
    os.makedirs(dir_path, exist_ok=True)
    for key, rows in data.items():
        # Replace path-unfriendly chars in the key (forward slashes, spaces)
        # to keep filenames clean across OSes.
        safe_key = "".join(c if (c.isalnum() or c in ("_", "-")) else "_"
                           for c in key)
        path = os.path.join(dir_path, f"{safe_key}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)


# ── Loaders ──────────────────────────────────────────────────────────────────

def load_bucket(
    cache_root: str,
    bucket: str,                      # "by_year" | "by_canonical" | ...
    key:    str,
) -> list[dict[str, Any]]:
    """Return the rows under ``<cache_root>/json/cache/<bucket>/<key>.json``.

    Empty list if the file doesn't exist or fails to parse — never raises.
    """
    safe_key = "".join(c if (c.isalnum() or c in ("_", "-")) else "_"
                       for c in str(key))
    path = os.path.join(cache_root, "json", "cache", bucket, f"{safe_key}.json")
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    return data if isinstance(data, list) else []
