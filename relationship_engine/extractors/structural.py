"""Structural relationships derived from ``tree_index.json``.

Two relation types come out of the tree alone:

- ``parent_child`` — every node-to-child link in the hierarchy
- ``same_section`` — every pair of pages inside the same leaf section

Walks the tree once; emits ``Relationship`` instances. No LLM, no IO
beyond the single tree-index file. Bounded by ``MAX_PAGES_PER_SECTION``
so a 200-page leaf section doesn't generate 200² edges.
"""

from __future__ import annotations

import json
import os
from typing import Any, Iterable

from relationship_engine.models import (
    PARENT_CHILD, RELATION_WEIGHTS, Relationship, SAME_SECTION,
)


# Cap pairwise edges at this many page-pairs per leaf section. A 30-page
# section emits 30 page entities and (30 choose 2) = 435 edges with no
# cap. We keep the smallest contiguous window so the relationships file
# stays under the 500 KB target on big reports.
MAX_PAGES_PER_SECTION = 12


def extract(tree_path: str) -> tuple[list[Relationship], dict[int, str]]:
    """Walk the tree index. Return (edges, page_to_section_title).

    ``page_to_section_title`` is a side-output other extractors reuse so
    they don't have to walk the tree again for section labels.
    """
    if not tree_path or not os.path.exists(tree_path):
        return [], {}
    try:
        with open(tree_path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return [], {}

    edges: list[Relationship] = []
    page_to_section: dict[int, str] = {}

    def _walk(node: dict[str, Any], parent_id: str | None = None) -> None:
        title = str(node.get("title") or "").strip()
        sp = int(node.get("start_page") or 0)
        ep = int(node.get("end_page") or sp)
        nid = str(node.get("node_id") or "")
        children = node.get("children") or []

        # Parent → child links by section title (used for traversal hints).
        if parent_id and nid:
            edges.append(Relationship(
                source=f"section:{parent_id}",
                target=f"section:{nid}",
                relation=PARENT_CHILD,
                weight=RELATION_WEIGHTS[PARENT_CHILD],
                detail=title,
            ))

        # Tag every page in this leaf section.
        if sp > 0:
            for p in range(sp, ep + 1):
                # Deepest match wins — children are walked after, overwriting
                # parent attribution to point at the most specific section.
                page_to_section.setdefault(p, title)

        # Pairwise same_section edges, but only for leaf nodes (no children)
        # and bounded so we don't blow up the JSON.
        if not children and sp > 0 and ep > sp:
            pages = list(range(sp, min(ep + 1, sp + MAX_PAGES_PER_SECTION)))
            for i, p1 in enumerate(pages):
                for p2 in pages[i + 1:]:
                    edges.append(Relationship(
                        source=f"page:{p1}",
                        target=f"page:{p2}",
                        relation=SAME_SECTION,
                        weight=RELATION_WEIGHTS[SAME_SECTION],
                        detail=title,
                    ))

        for child in children:
            _walk(child, parent_id=nid or parent_id)

    for top in data.get("children") or []:
        _walk(top)

    # Update page_to_section with deepest-leaf attribution by walking
    # again, this time only on leaves. The first pass already filled in
    # any ancestor; the second writes specifically for leaves.
    def _walk_leaves(node: dict[str, Any]) -> None:
        children = node.get("children") or []
        sp = int(node.get("start_page") or 0)
        ep = int(node.get("end_page") or sp)
        title = str(node.get("title") or "").strip()
        if not children and sp > 0 and title:
            for p in range(sp, ep + 1):
                page_to_section[p] = title  # leaf wins
        for c in children:
            _walk_leaves(c)

    for top in data.get("children") or []:
        _walk_leaves(top)

    return edges, page_to_section


def iter_pages(tree_path: str) -> Iterable[int]:
    """Yield every page number that appears in the tree. Used by the
    builder to bootstrap the page-entity map even for pages that have
    no KPIs / tables / images attached."""
    edges, p2s = extract(tree_path)
    for p in p2s:
        yield int(p)
