"""Co-located table + chart relationships.

Reads ``table_engine/output/json/tbl_*.json`` and
``vision_engine/output/json/img_*.json`` and emits two kinds of edges:

- ``same_table``  — different rows in the same table (table_id base) on
  the same page (rare but happens with split / continuation tables)
- ``table_chart`` — a table on page N and a chart on page N (or N±1)
  that almost certainly visualizes the same data
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any

from relationship_engine.models import (
    RELATION_WEIGHTS, Relationship, SAME_TABLE, TABLE_CHART,
)


def extract(
    tables_dir: str,
    images_dir: str,
) -> tuple[list[Relationship], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return ``(edges, table_entities, image_entities)``."""
    edges: list[Relationship] = []
    table_entities: dict[str, dict[str, Any]] = {}
    image_entities: dict[str, dict[str, Any]] = {}

    tables_by_page: dict[int, list[dict[str, Any]]] = {}
    images_by_page: dict[int, list[dict[str, Any]]] = {}

    if tables_dir and os.path.isdir(os.path.join(tables_dir, "json")):
        pattern = os.path.join(tables_dir, "json", "tbl_p*_*.json")
        for path in sorted(glob.glob(pattern)):
            try:
                with open(path, encoding="utf-8") as f:
                    t = json.load(f)
            except Exception:
                continue
            page = int(t.get("page_number") or 0)
            tid = str(t.get("table_id") or "").strip()
            if page <= 0 or not tid:
                continue
            table_entities[tid] = {
                "type":      "table",
                "page":      page,
                "title":     str(t.get("title") or "").strip(),
                "units":     str(t.get("units") or ""),
                "headers":   list(t.get("headers") or []),
            }
            tables_by_page.setdefault(page, []).append(t)

    if images_dir and os.path.isdir(os.path.join(images_dir, "json")):
        pattern = os.path.join(images_dir, "json", "img_p*_*.json")
        for path in sorted(glob.glob(pattern)):
            try:
                with open(path, encoding="utf-8") as f:
                    img = json.load(f)
            except Exception:
                continue
            page = int(img.get("page_number") or 0)
            iid = str(img.get("image_id") or "").strip()
            if page <= 0 or not iid:
                continue
            image_entities[iid] = {
                "type":       "image",
                "page":       page,
                "title":      str(img.get("title") or "").strip(),
                "chart_type": str(img.get("chart_type") or img.get("type") or ""),
            }
            images_by_page.setdefault(page, []).append(img)

    # same_table: multiple table_ids on the same page that share a title.
    for page, ts in tables_by_page.items():
        for i, t1 in enumerate(ts):
            for t2 in ts[i + 1:]:
                title1 = (t1.get("title") or "").strip()
                title2 = (t2.get("title") or "").strip()
                if not title1 or not title2:
                    continue
                if _titles_match(title1, title2):
                    edges.append(Relationship(
                        source=str(t1.get("table_id") or ""),
                        target=str(t2.get("table_id") or ""),
                        relation=SAME_TABLE,
                        weight=RELATION_WEIGHTS[SAME_TABLE],
                        detail=title1,
                    ))

    # table_chart: a table on page N and an image on page N or N±1.
    for tpage, ts in tables_by_page.items():
        for delta in (0, -1, 1):
            ipage = tpage + delta
            if ipage not in images_by_page:
                continue
            for t in ts:
                for img in images_by_page[ipage]:
                    if not _table_chart_likely_related(t, img):
                        continue
                    edges.append(Relationship(
                        source=str(t.get("table_id") or ""),
                        target=str(img.get("image_id") or ""),
                        relation=TABLE_CHART,
                        weight=RELATION_WEIGHTS[TABLE_CHART],
                        detail=f"{(t.get('title') or '').strip()} / "
                               f"{(img.get('title') or '').strip()}",
                    ))

    return edges, table_entities, image_entities


def _titles_match(a: str, b: str) -> bool:
    """Cheap title equivalence: lowercase, strip, ignore trailing
    "(continued)"."""
    norm = lambda s: s.lower().replace("(continued)", "").replace(  # noqa: E731
        "(contd)", ""
    ).strip()
    return norm(a) == norm(b) and bool(norm(a))


def _table_chart_likely_related(t: dict[str, Any], img: dict[str, Any]) -> bool:
    """Heuristic: the table title and image title share at least one
    substantive token (length ≥ 4 chars), OR the image's key_values
    labels overlap with table headers."""
    title_t = (t.get("title") or "").lower()
    title_i = (img.get("title") or "").lower()
    if title_t and title_i:
        toks_t = {w for w in title_t.split() if len(w) >= 4}
        toks_i = {w for w in title_i.split() if len(w) >= 4}
        if toks_t & toks_i:
            return True

    headers = {str(h).lower() for h in (t.get("headers") or []) if h}
    if not headers:
        return False
    kv_labels = {
        str(kv.get("label") or "").lower()
        for kv in (img.get("key_values") or [])
    }
    return bool(headers & kv_labels)
