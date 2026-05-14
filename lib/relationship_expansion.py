"""Query-time cross-page expansion using ``output/relationships.json``.

Reads the relationship index produced by ``relationship_engine.builder``
and, when the query intent calls for it (comparison or multi-entity),
adds related pages to the search result's ``selected_nodes`` so the
QA engine sees evidence from sections the tree search alone wouldn't
have surfaced.

Bounded by ``max_added_pages`` (default 4) on top of existing
``MAX_PAGES_IN_CONTEXT=4`` from qa_engine.config; the expander only
grows the *candidate pool*, not the final prompt.

Module-level cache: the JSON file gets read once per (path, mtime) pair
and reused across queries in the same process.
"""

from __future__ import annotations

import json
import os
import threading
import time
import warnings
from typing import Any


_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()


def _load(path: str) -> dict[str, Any] | None:
    """Read the relationships file; cached by (path, mtime). Returns
    None when the file is missing or malformed."""
    if not path or not os.path.exists(path):
        return None
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    with _CACHE_LOCK:
        cached = _CACHE.get(path)
        if cached and cached[0] == mtime:
            return cached[1]
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        warnings.warn(f"[relationships] failed to load {path}: {exc}")
        return None
    if not isinstance(data, dict) or data.get("version") != 1:
        return None
    with _CACHE_LOCK:
        _CACHE[path] = (mtime, data)
    return data


# ── Public API ──────────────────────────────────────────────────────────────

# Relations weighted by query intent. Comparison/trend queries get heavy
# weight on year_pair / period_pair / same_kpi; explanation queries lean
# on same_section.
_RELATION_WEIGHTS_BY_INTENT: dict[str, dict[str, float]] = {
    "comparison": {
        "same_kpi":     1.00, "year_pair": 1.00, "period_pair": 0.90,
        "same_table":   0.70, "table_chart": 0.55,
        "same_section": 0.30, "cited":      0.40,
    },
    "growth_trend": {
        "year_pair":    1.00, "period_pair": 0.90, "same_kpi": 0.85,
        "table_chart":  0.65, "same_section": 0.30, "cited": 0.30,
    },
    "default": {  # multi-entity but not comparison-flagged
        "same_kpi":     0.85, "same_section": 0.55,
        "year_pair":    0.50, "table_chart":  0.50, "cited": 0.40,
    },
}


def should_expand(intent: dict[str, Any] | None, route: str | None) -> bool:
    """True when the query asks for comparison or multi-entity reasoning.

    The expander skips KPI fast-path queries (those don't reach this
    function — they short-circuit in query.py before tree search) and
    pure metadata lookups (which also short-circuit).
    """
    if route == "ROUTE_COMPARISON":
        return True
    if intent is None:
        return False
    if intent.get("requires_comparison"):
        return True
    if intent.get("intent") in ("comparison", "growth_trend"):
        return True
    entities = intent.get("entities") or {}
    total = sum(
        len(v or [])
        for k, v in entities.items()
        if k in ("regions", "companies", "products", "metrics", "years")
    )
    return total >= 2


def expand(
    selected_nodes: list[Any],
    intent: dict[str, Any],
    relationships_path: str,
    max_added_pages: int = 4,
    verbose: bool = False,
) -> tuple[list[Any], int]:
    """Augment ``selected_nodes`` with up to ``max_added_pages`` related
    pages drawn from the relationships index.

    Args:
        selected_nodes: list of ``SearchNode`` dataclass instances. Mutated
            via append; the original list is returned along with a count
            of nodes actually added.
        intent:         QueryIntent dict.
        relationships_path: path to ``output/relationships.json``.
        max_added_pages: hard cap on added candidates.
        verbose:        log added pages with their relation type.

    Returns ``(selected_nodes, n_added)``.
    """
    if max_added_pages <= 0 or not selected_nodes:
        return selected_nodes, 0
    data = _load(relationships_path)
    if data is None:
        return selected_nodes, 0

    by_entity = data.get("by_entity") or {}
    edges = data.get("edges") or []
    entities = data.get("entities") or {}
    if not by_entity or not edges:
        return selected_nodes, 0

    intent_label = str((intent or {}).get("intent", "")).lower()
    rel_weights = _RELATION_WEIGHTS_BY_INTENT.get(
        intent_label, _RELATION_WEIGHTS_BY_INTENT["default"]
    )

    # Already-known pages (so we don't re-add them as expansions).
    known_pages: set[int] = set()
    for n in selected_nodes:
        sp = int(getattr(n, "start_page", 0) or 0)
        ep = int(getattr(n, "end_page", sp) or sp)
        if sp > 0:
            for p in range(sp, ep + 1):
                known_pages.add(p)

    # For each selected page, collect "anchor entities" we can follow:
    # the page itself plus any KPI/table/image entity that lives on that
    # page. This lets us follow year_pair edges between two KPI entities
    # whose pages are otherwise unrelated.
    candidates: dict[int, dict[str, Any]] = {}  # page -> {score, relation, source_node}
    for n in selected_nodes:
        sp = int(getattr(n, "start_page", 0) or 0)
        ep = int(getattr(n, "end_page", sp) or sp)
        if sp <= 0:
            continue
        anchors: list[str] = []
        for p in range(sp, ep + 1):
            anchors.append(f"page:{p}")
            page_ent = entities.get(f"page:{p}") or {}
            for kid in (page_ent.get("kpis") or []):
                if not kid:
                    continue
                # Reverse-lookup: find the kpi entity ids that match this canonical
                # AND live on this page. Cheaper than scanning all entities.
                # Since kpi ids are "kpi:<canon>:<year>", we'd need year info to
                # construct exactly; instead scan all kpi:<canonical>:* entities.
                prefix = f"kpi:{kid}:"
                for ent_id, ent in entities.items():
                    if ent_id.startswith(prefix) and (ent or {}).get("page") == p:
                        anchors.append(ent_id)
            for tid in (page_ent.get("tables") or []):
                if tid:
                    anchors.append(tid)
            for iid in (page_ent.get("images") or []):
                if iid:
                    anchors.append(iid)

        for anchor in anchors:
            for edge_idx in by_entity.get(anchor, []) or []:
                if edge_idx < 0 or edge_idx >= len(edges):
                    continue
                edge = edges[edge_idx]
                rel = edge.get("relation", "")
                w = rel_weights.get(rel, 0.0)
                if w <= 0:
                    continue
                other = edge.get("target") if edge.get("source") == anchor else edge.get("source")
                if not other:
                    continue
                target_page = _resolve_to_page(other, entities)
                if target_page is None or target_page in known_pages:
                    continue
                score = float(edge.get("weight", 0.0)) * w
                slot = candidates.get(target_page)
                if slot is None or score > slot["score"]:
                    candidates[target_page] = {
                        "score":    score,
                        "relation": rel,
                        "detail":   edge.get("detail", ""),
                        "from":     n,
                    }

    if not candidates:
        return selected_nodes, 0

    # Take top-k by score.
    ranked = sorted(
        candidates.items(), key=lambda kv: kv[1]["score"], reverse=True
    )[:max_added_pages]

    # Build new SearchNode dataclasses for the appended candidates.
    from tree_search.models.search_node import SearchNode  # noqa: PLC0415
    n_added = 0
    for page, info in ranked:
        section_title = ""
        page_ent = entities.get(f"page:{page}") or {}
        section_title = str(page_ent.get("section") or "")
        new_node = SearchNode(
            node_id=f"rel_p{page}",
            title=section_title or f"Related page {page}",
            summary=str(info.get("detail") or "")[:160],
            level="section",
            start_page=int(page),
            end_page=int(page),
            score=float(info["score"]),
            metadata={
                "from_relationship": info["relation"],
                "from_node":         getattr(info["from"], "node_id", ""),
                "expansion":         True,
            },
        )
        selected_nodes.append(new_node)
        n_added += 1
        if verbose:
            print(f"  [relationships] +page {page} via {info['relation']} "
                  f"(score={info['score']:.3f}) {info['detail']!r}")

    return selected_nodes, n_added


def _resolve_to_page(entity_id: str, entities: dict[str, Any]) -> int | None:
    """Map an entity id to a page number when possible.

    - ``page:N`` → N
    - ``kpi:..:..``, ``tbl_..``, ``img_..`` → entities[id].page when present
    """
    if not entity_id:
        return None
    if entity_id.startswith("page:"):
        try:
            return int(entity_id.split(":", 1)[1])
        except (ValueError, IndexError):
            return None
    ent = entities.get(entity_id)
    if isinstance(ent, dict):
        page = ent.get("page")
        if isinstance(page, int) and page > 0:
            return page
    return None


def clear_cache() -> None:
    """Test hook — drop the in-process cache."""
    with _CACHE_LOCK:
        _CACHE.clear()


def stats() -> dict[str, Any]:
    """Expose cache state for diagnostics."""
    with _CACHE_LOCK:
        return {
            "cached_files": len(_CACHE),
            "paths":        sorted(_CACHE.keys()),
            "checked_at":   time.time(),
        }
