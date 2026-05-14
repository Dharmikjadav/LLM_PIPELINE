"""
Load the document tree from Step-2 hierarchy.json or Step-3 tree_index.json.

Also loads QueryIntent from Step-4 output (or accepts a raw query string).
"""

from __future__ import annotations

import json
import os

from tree_search.models.search_node import SearchNode


def load_tree(tree_path: str) -> tuple[list[SearchNode], int]:
    """Load and normalise a document tree from JSON.

    Accepts:
        - tree_index.json  from Step 3 (preferred — has summaries + page ranges)
        - hierarchy.json   from Step 2 (fallback — uses text_snippet + page_number)

    Returns:
        (top_level_nodes, total_pages)
    """
    if not os.path.isfile(tree_path):
        raise FileNotFoundError(f"Tree file not found: {tree_path!r}")

    with open(tree_path, encoding="utf-8") as fh:
        data = json.load(fh)

    total_pages = int(data.get("total_pages", 1))
    raw_children = data.get("children", [])

    nodes = [SearchNode.from_raw(raw, depth=0) for raw in raw_children]
    return nodes, total_pages


def load_query_intent(intent_path: str) -> dict:
    """Load a saved QueryIntent JSON file from Step 4.

    Returns:
        Dict with keys: original_query, keywords, likely_sections,
        entities, intent, requires_comparison, answer_type, etc.
    """
    if not os.path.isfile(intent_path):
        raise FileNotFoundError(f"QueryIntent file not found: {intent_path!r}")
    with open(intent_path, encoding="utf-8") as fh:
        return json.load(fh)


def intent_from_query(query: str) -> dict:
    """Build a minimal intent dict from a raw query string (no Step 4 needed).

    Useful for quick testing without running the full pipeline.
    """
    words = [w.lower() for w in query.split() if len(w) > 2]
    return {
        "original_query": query,
        "normalized_query": query.lower(),
        "main_topic": " ".join(words[:3]),
        "intent": "explanation",
        "entities": {
            "regions": [], "companies": [], "products": [],
            "years": [], "currencies": [], "departments": [], "metrics": [],
        },
        "likely_sections": [],
        "keywords": words[:8],
        "requires_table_data": False,
        "requires_comparison": False,
        "answer_type": "text_explanation",
        "confidence": 0.5,
    }


def flatten_tree(nodes: list[SearchNode]) -> list[SearchNode]:
    """Return a flat list of all nodes (BFS order) — for scoring the full tree."""
    result: list[SearchNode] = []
    queue = list(nodes)
    while queue:
        node = queue.pop(0)
        result.append(node)
        queue.extend(node.children)
    return result
