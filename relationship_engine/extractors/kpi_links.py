"""KPI-driven relationships derived from ``kpi_engine`` output.

Reuses the cache buckets the KPI engine already produces:
``by_canonical/<key>.json`` (all years for one metric) and the flat
``kpi_index.json``. No re-extraction.

Three relation types:
  - ``same_kpi``    — two pages mention the same canonical metric
  - ``year_pair``   — same metric across adjacent / nearby years
  - ``period_pair`` — same metric + year, different quarters (Q1..Q4)
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any

from relationship_engine.models import (
    PERIOD_PAIR, RELATION_WEIGHTS, Relationship, SAME_KPI, YEAR_PAIR,
)


# Cap the per-canonical fan-out so a metric with 50+ extractions across
# a long-form report doesn't blow up. Same threshold as
# ``structural.MAX_PAGES_PER_SECTION``.
MAX_PAIRS_PER_GROUP = 12


def extract(kpi_dir: str) -> tuple[list[Relationship], dict[str, dict[str, Any]]]:
    """Return ``(edges, kpi_entities)``.

    ``kpi_entities`` is a dict ``{kpi_entity_id: {type, page, value, ...}}``
    keyed by ``"kpi:<canonical>:<year>"``. The builder merges this into
    the top-level ``entities`` map.
    """
    edges: list[Relationship] = []
    kpi_entities: dict[str, dict[str, Any]] = {}

    cache_dir = os.path.join(kpi_dir, "json", "cache", "by_canonical")
    if not os.path.isdir(cache_dir):
        return edges, kpi_entities

    for path in sorted(glob.glob(os.path.join(cache_dir, "*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                rows = json.load(f) or []
        except Exception:
            continue
        if not isinstance(rows, list) or not rows:
            continue
        canonical = os.path.splitext(os.path.basename(path))[0]
        edges.extend(_emit_for_canonical(canonical, rows, kpi_entities))

    return edges, kpi_entities


def _emit_for_canonical(
    canonical: str,
    rows: list[dict[str, Any]],
    kpi_entities: dict[str, dict[str, Any]],
) -> list[Relationship]:
    """Build edges for one ``by_canonical/<key>.json`` bucket."""
    edges: list[Relationship] = []

    # Group rows by year so we can build year_pair / period_pair links
    # without quadratic blow-up.
    by_year: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        year = str(r.get("year") or "").strip()
        if not year:
            continue
        by_year.setdefault(year, []).append(r)

        page = int(r.get("page") or 0)
        if page <= 0:
            continue
        ent_id = f"kpi:{canonical}:{year}"
        # Keep the highest-confidence row's metadata as the entity record.
        existing = kpi_entities.get(ent_id)
        if existing is None or float(r.get("confidence") or 0.0) > float(
            existing.get("confidence") or 0.0
        ):
            kpi_entities[ent_id] = {
                "type":      "kpi",
                "page":      page,
                "canonical": canonical,
                "year":      year,
                "value":     r.get("value"),
                "value_raw": r.get("value_raw"),
                "section":   r.get("section"),
                "confidence": float(r.get("confidence") or 0.0),
            }

    # 1. same_kpi — every pair of pages mentioning this canonical, capped.
    page_set: list[int] = []
    seen_pages: set[int] = set()
    for r in rows:
        p = int(r.get("page") or 0)
        if p > 0 and p not in seen_pages:
            seen_pages.add(p)
            page_set.append(p)
    page_set.sort()
    pages = page_set[:MAX_PAIRS_PER_GROUP]
    for i, p1 in enumerate(pages):
        for p2 in pages[i + 1:]:
            edges.append(Relationship(
                source=f"page:{p1}",
                target=f"page:{p2}",
                relation=SAME_KPI,
                weight=RELATION_WEIGHTS[SAME_KPI],
                detail=canonical,
            ))

    # 2. year_pair — link adjacent years for trend questions.
    sorted_years = sorted(by_year.keys())
    for y1, y2 in zip(sorted_years, sorted_years[1:]):
        if not _are_year_adjacent(y1, y2):
            continue
        for r1 in by_year[y1]:
            for r2 in by_year[y2]:
                p1, p2 = int(r1.get("page") or 0), int(r2.get("page") or 0)
                if p1 <= 0 or p2 <= 0 or p1 == p2:
                    continue
                edges.append(Relationship(
                    source=f"kpi:{canonical}:{y1}",
                    target=f"kpi:{canonical}:{y2}",
                    relation=YEAR_PAIR,
                    weight=RELATION_WEIGHTS[YEAR_PAIR],
                    detail=f"{canonical} {y1}->{y2}",
                ))

    # 3. period_pair — same year, different quarters.
    for year, items in by_year.items():
        quarters: dict[int, dict[str, Any]] = {}
        for r in items:
            q = r.get("period_quarter")
            if isinstance(q, int) and 1 <= q <= 4:
                quarters[q] = r
        qs = sorted(quarters.keys())
        for q1, q2 in zip(qs, qs[1:]):
            edges.append(Relationship(
                source=f"kpi:{canonical}:{year}",
                target=f"kpi:{canonical}:{year}",
                relation=PERIOD_PAIR,
                weight=RELATION_WEIGHTS[PERIOD_PAIR],
                detail=f"{canonical} {year} Q{q1}->Q{q2}",
            ))

    return edges


def _are_year_adjacent(y1: str, y2: str) -> bool:
    """True when the two year strings differ by 1 or 2 numerically.

    Handles ``"2023"`` ↔ ``"2024"``. Garbage strings short-circuit False.
    """
    try:
        return abs(int(y1) - int(y2)) <= 2
    except (TypeError, ValueError):
        return False
