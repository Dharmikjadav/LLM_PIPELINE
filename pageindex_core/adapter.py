"""
Adapter: convert VectifyAI's PageIndex output into this project's existing
``tree_index/output/tree_index.json`` shape, so that tree_search/, qa_engine/
and every other downstream consumer keep working without modification.

Shape differences handled here
──────────────────────────────
  VectifyAI                    →  this project
  ───────────────                 ─────────────
  structure                   →  children
  start_index / end_index     →  start_page / end_page
  nodes                       →  children
  (no level / tables / images)→  level="section", tables=[], images=[]
"""

from __future__ import annotations

import json
import os
from typing import Any


def _count_nodes(children: list[dict[str, Any]]) -> int:
    total = len(children)
    for c in children:
        total += _count_nodes(c.get("children", []))
    return total


def _convert_node(node: dict[str, Any]) -> dict[str, Any]:
    """Recursively convert one VectifyAI node into the project schema."""
    children_raw = node.get("nodes", []) or []
    children = [_convert_node(c) for c in children_raw]

    start = int(node.get("start_index") or node.get("start_page") or 1)
    end   = int(node.get("end_index")   or node.get("end_page")   or start)

    return {
        "node_id":    str(node.get("node_id", "")),
        "title":      str(node.get("title", "")).strip(),
        "level":      "section",
        "start_page": start,
        "end_page":   end,
        "summary":    str(node.get("summary", "")),
        "children":   children,
        "tables":     [],
        "images":     [],
        "metadata": {
            "font_size":      0.0,
            "is_bold":        False,
            "bbox":           [],
            "original_level": None,
            "source":         "pageindex_core",
        },
    }


def to_tree_index_format(
    pageindex_result: dict[str, Any],
    total_pages: int,
) -> dict[str, Any]:
    """Convert the dict returned by ``page_index()`` into tree_index.json shape.

    Args:
        pageindex_result: ``{"doc_name": ..., "structure": [...]}`` from page_index().
        total_pages:      Total page count of the source PDF.

    Returns:
        ``{"total_pages": N, "node_count": M, "children": [...]}``
    """
    structure = pageindex_result.get("structure", []) or []
    children = [_convert_node(n) for n in structure]
    return {
        "total_pages": int(total_pages),
        "node_count":  _count_nodes(children),
        "children":    children,
        "metadata": {
            "builder":         "pageindex_core",
            "doc_name":        pageindex_result.get("doc_name", ""),
            "doc_description": pageindex_result.get("doc_description", ""),
        },
    }


def write_tree_index_json(
    payload: dict[str, Any],
    output_dir: str = "tree_index/output",
    filename:   str = "tree_index.json",
) -> str:
    """Write ``payload`` to ``<output_dir>/<filename>`` and return the path."""
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path
