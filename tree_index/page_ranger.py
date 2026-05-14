"""
Page range computation: assigns start_page and end_page to every node.

Algorithm
─────────
Work recursively on each level's sibling list:

  node[i].end_page = node[i+1].start_page - 1   (for non-last siblings)
  node[-1].end_page = parent_end_page             (last sibling inherits parent)

  Then recurse into children with the node's own end_page as the ceiling.

  A node's start_page comes from the hierarchy (page_number from Step 2).
  end_page is always ≥ start_page (clamped).

Example result for a 298-page document:

  chapter "Contents"        start=4   end=4
  chapter "Revenue"         start=10  end=25
    section "Q1"            start=10  end=14
    section "Q2"            start=15  end=25
  chapter "Expenses"        start=26  end=298
"""

from __future__ import annotations


def assign_page_ranges(
    nodes: list[dict],
    parent_end_page: int,
) -> None:
    """Mutate each node dict in-place to add ``end_page``.

    Args:
        nodes:           Sibling list of node dicts (from hierarchy.json children).
        parent_end_page: The end_page ceiling inherited from the parent.
    """
    for i, node in enumerate(nodes):
        start = node.get("page_number", 1)
        node["start_page"] = start

        # Determine end_page from the next sibling's start, or inherit from parent.
        if i + 1 < len(nodes):
            next_start = nodes[i + 1].get("page_number", start)
            end = max(start, next_start - 1)
        else:
            end = max(start, parent_end_page)

        node["end_page"] = end

        # Recurse into children with this node's end_page as their ceiling.
        children = node.get("children", [])
        if children:
            assign_page_ranges(children, end)


def assign_node_ids(nodes: list[dict], prefix: str = "") -> None:
    """Mutate each node dict in-place to replace node_id with a structured ID.

    IDs are zero-padded 3-digit numbers at each level, dot-joined:
        "001", "002", ...
        "001.001", "001.002", ...
        "001.001.001", ...

    Args:
        nodes:  Sibling list of node dicts.
        prefix: Parent ID prefix (empty string for root children).
    """
    for i, node in enumerate(nodes):
        segment = f"{i + 1:03d}"
        node_id = f"{prefix}.{segment}" if prefix else segment
        node["node_id"] = node_id

        children = node.get("children", [])
        if children:
            assign_node_ids(children, node_id)
