"""Orchestrator: run all extractors, merge results, write the final JSON.

Public entry: ``build_relationships(...)``. Called as a new
``run_pipeline.py`` stage after KPI extraction.

The build is purely on-disk → in-memory → JSON. No LLM, no vision, no
network. Cost on a 200-page report: ~5–10 s.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from relationship_engine.extractors import (
    citations as _citations,
    kpi_links as _kpi_links,
    structural as _structural,
    table_chart as _table_chart,
)
from relationship_engine.models import Relationship


# Cap edges per entity in ``by_entity`` so the JSON stays small even
# when the same page is the source/target of dozens of relations.
MAX_EDGES_PER_ENTITY = 32

VERSION = 1


def build_relationships(
    pages_dir: str,
    tables_dir: str,
    images_dir: str,
    kpi_dir: str,
    tree_path: str,
    out_path: str,
    doc_id: str | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Build the relationship index and write it to ``out_path``.

    Returns the in-memory dict that was written (so callers can hand it
    straight to query-time consumers without re-reading the file).
    """
    started = time.perf_counter()

    # ── 1. Structural — also gives us page → section attribution. ──────────
    structural_edges, page_to_section = _structural.extract(tree_path)

    # ── 2. KPI links — same_kpi / year_pair / period_pair. ─────────────────
    kpi_edges, kpi_entities = _kpi_links.extract(kpi_dir)

    # ── 3. Table ↔ chart co-location. ──────────────────────────────────────
    tc_edges, table_entities, image_entities = _table_chart.extract(
        tables_dir, images_dir,
    )

    # ── 4. Citations — needs total page count to bound targets. ────────────
    total_pages = _max_page(page_to_section, kpi_entities, table_entities, image_entities)
    citation_edges = _citations.extract(pages_dir, total_pages=total_pages)

    # ── 5. Resolve citation sentinels (tableref:4.2 / figref:7) to concrete
    # table_id / image_id when we can, drop the rest.
    table_by_label   = _index_tables_by_caption_number(table_entities)
    image_by_label   = _index_images_by_caption_number(image_entities)
    resolved_citations: list[Relationship] = []
    for edge in citation_edges:
        if edge.target.startswith("tableref:"):
            label = edge.target.split(":", 1)[1]
            tid = table_by_label.get(label)
            if tid:
                resolved_citations.append(Relationship(
                    source=edge.source, target=tid,
                    relation=edge.relation, weight=edge.weight,
                    detail=edge.detail,
                ))
            # else drop — soft reference we can't resolve
        elif edge.target.startswith("figref:"):
            label = edge.target.split(":", 1)[1]
            iid = image_by_label.get(label)
            if iid:
                resolved_citations.append(Relationship(
                    source=edge.source, target=iid,
                    relation=edge.relation, weight=edge.weight,
                    detail=edge.detail,
                ))
        else:
            resolved_citations.append(edge)

    all_edges: list[Relationship] = (
        structural_edges + kpi_edges + tc_edges + resolved_citations
    )

    # ── 6. Build top-level entities map. ───────────────────────────────────
    entities: dict[str, dict[str, Any]] = {}
    # Pages first; section_title comes from the structural walk.
    for page, section in page_to_section.items():
        entities[f"page:{page}"] = {
            "type":    "page",
            "section": section,
            "kpis":    [],   # filled below
            "tables":  [],
            "images":  [],
        }
    # Pages mentioned only in KPI extractor (no tree mapping) — backfill.
    for ent in kpi_entities.values():
        page = ent.get("page")
        if isinstance(page, int) and page > 0:
            entities.setdefault(
                f"page:{page}",
                {"type": "page", "section": "", "kpis": [], "tables": [], "images": []},
            )
    for ent in table_entities.values():
        page = ent.get("page")
        if isinstance(page, int) and page > 0:
            entities.setdefault(
                f"page:{page}",
                {"type": "page", "section": "", "kpis": [], "tables": [], "images": []},
            )
    for ent in image_entities.values():
        page = ent.get("page")
        if isinstance(page, int) and page > 0:
            entities.setdefault(
                f"page:{page}",
                {"type": "page", "section": "", "kpis": [], "tables": [], "images": []},
            )

    entities.update(kpi_entities)
    entities.update(table_entities)
    entities.update(image_entities)

    # Cross-link page entities with the kpi/table/image ids that live on them.
    for kid, ent in kpi_entities.items():
        page_id = f"page:{ent.get('page')}"
        if page_id in entities:
            entities[page_id]["kpis"].append(ent.get("canonical"))
    for tid, ent in table_entities.items():
        page_id = f"page:{ent.get('page')}"
        if page_id in entities:
            entities[page_id]["tables"].append(tid)
    for iid, ent in image_entities.items():
        page_id = f"page:{ent.get('page')}"
        if page_id in entities:
            entities[page_id]["images"].append(iid)

    # ── 7. Dedupe edges (source, target, relation). ────────────────────────
    seen: set[tuple[str, str, str]] = set()
    unique_edges: list[Relationship] = []
    for e in all_edges:
        key = (e.source, e.target, e.relation)
        if key in seen:
            continue
        seen.add(key)
        unique_edges.append(e)

    # ── 8. Build the by_entity adjacency map. ──────────────────────────────
    by_entity: dict[str, list[int]] = {}
    for idx, e in enumerate(unique_edges):
        by_entity.setdefault(e.source, []).append(idx)
        # Treat undirected relations (same_section, same_kpi, period_pair)
        # symmetrically so a query landing on `target` also discovers
        # `source` without scanning the full edge list.
        if e.relation in {"same_section", "same_kpi", "year_pair",
                          "period_pair", "same_table", "table_chart"}:
            by_entity.setdefault(e.target, []).append(idx)

    # Cap per-entity adjacency length (keep the highest-weight edges).
    for ent_id, idxs in by_entity.items():
        if len(idxs) <= MAX_EDGES_PER_ENTITY:
            continue
        idxs.sort(key=lambda i: unique_edges[i].weight, reverse=True)
        by_entity[ent_id] = idxs[:MAX_EDGES_PER_ENTITY]

    out_doc = {
        "version":  VERSION,
        "doc_id":   doc_id or _derive_doc_id(out_path),
        "built_at": time.time(),
        "build_seconds": round(time.perf_counter() - started, 3),
        "entities": entities,
        "edges":    [e.to_dict() for e in unique_edges],
        "by_entity": by_entity,
        "stats": {
            "structural":  len(structural_edges),
            "kpi_links":   len(kpi_edges),
            "table_chart": len(tc_edges),
            "citations":   len(resolved_citations),
            "total":       len(unique_edges),
            "entities":    len(entities),
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_doc, f, indent=2, ensure_ascii=False, sort_keys=False)

    if verbose:
        s = out_doc["stats"]
        print(f"[relationship_engine] {s['total']} edges across "
              f"{s['entities']} entities  "
              f"(structural={s['structural']} kpi={s['kpi_links']} "
              f"tc={s['table_chart']} cite={s['citations']})  -> {out_path}  "
              f"in {out_doc['build_seconds']:.1f}s")
    return out_doc


# ── Helpers ─────────────────────────────────────────────────────────────────

def _max_page(*maps) -> int:
    out = 0
    for m in maps:
        for v in (m or {}).values():
            if isinstance(v, dict):
                p = v.get("page")
                if isinstance(p, int) and p > out:
                    out = p
            elif isinstance(v, str):  # page_to_section keys are ints, this branch unused
                continue
        if isinstance(m, dict):
            for k in m:
                if isinstance(k, int) and k > out:
                    out = k
    return out or 1


def _derive_doc_id(out_path: str) -> str:
    """Best-effort: parent directory name of out_path. Matches what
    other parts of the system use as the corpus doc_id."""
    parent = os.path.basename(os.path.dirname(os.path.abspath(out_path)))
    return parent or "doc"


def _index_tables_by_caption_number(
    table_entities: dict[str, dict[str, Any]],
) -> dict[str, str]:
    """Map "4.2" → "tbl_NNN_NN" by parsing the table title.

    Returns a label-to-id map. Drops collisions silently — the citation
    extractor pattern is fuzzy enough that "Table 4.2" + "Table 4.2.1"
    can both appear. We keep the first match.
    """
    import re  # noqa: PLC0415
    out: dict[str, str] = {}
    pat = re.compile(r"\btable\s+(\d+(?:\.\d+)?)", re.IGNORECASE)
    for tid, ent in table_entities.items():
        title = (ent.get("title") or "")
        m = pat.search(title)
        if m:
            out.setdefault(m.group(1), tid)
    return out


def _index_images_by_caption_number(
    image_entities: dict[str, dict[str, Any]],
) -> dict[str, str]:
    import re  # noqa: PLC0415
    out: dict[str, str] = {}
    pat = re.compile(r"\b(?:figure|fig\.?)\s+(\d+(?:\.\d+)?)", re.IGNORECASE)
    for iid, ent in image_entities.items():
        title = (ent.get("title") or "")
        m = pat.search(title)
        if m:
            out.setdefault(m.group(1), iid)
    return out
