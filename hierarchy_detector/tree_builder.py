"""
Stack-based document hierarchy tree builder.

Algorithm
─────────
Maintain a stack of open ancestor nodes.  For each incoming heading (sorted
by page order):

  1.  While the stack top has rank >= the new heading's rank, pop it.
      ("rank" is the numeric priority in LEVEL_RANK: title=0, chapter=1, …)
  2.  Attach the new heading as a child of the current stack top.
  3.  Push the new heading onto the stack.

Special handling:
  - A virtual ROOT node is the permanent stack bottom (never popped).
  - Bullet points are always attached to the current stack top without
    being pushed (they cannot have children).
  - Tables/images from each page are attached to the nearest ancestor
    heading whose page_number matches.
  - Body text snippets are taken from the page's raw_text up to 300 chars
    after the heading position and stored on the node.
"""

from __future__ import annotations

from hierarchy_detector.models.node import HierarchyNode, LEVEL_RANK


# Sentinel rank for the virtual root.
_ROOT_RANK = -1


def build_tree(
    classified_headings: list[dict],
    pages: list[dict],
) -> HierarchyNode:
    """Build a full hierarchy tree from classified headings.

    Args:
        classified_headings: Output of llm_analyzer.apply_style_mapping() —
            each dict has ``hierarchy_level`` plus page_number, text, etc.
        pages: Full page list from the loader (for text snippets,
               tables, images, and bullets).

    Returns:
        A virtual ROOT HierarchyNode whose children are the top-level nodes
        (titles, chapters, etc.).
    """
    # Index pages for O(1) lookup.
    page_index: dict[int, dict] = {p["page_number"]: p for p in pages}

    # Virtual root — never shown in output, just anchor for the stack.
    root = HierarchyNode.make(
        level="root",
        text="__ROOT__",
        page_number=0,
        metadata={"total_pages": len(pages)},
    )
    root.rank  # property access to verify it works
    # Manually set rank for root.
    object.__setattr__(root, "_rank_override", _ROOT_RANK)

    stack: list[HierarchyNode] = [root]

    for heading in classified_headings:
        level = heading.get("hierarchy_level", "section")
        new_rank = LEVEL_RANK.get(level, 5)

        # Pop stack until we find a node that outranks the new heading.
        while len(stack) > 1 and _node_rank(stack[-1]) >= new_rank:
            stack.pop()

        node = HierarchyNode.make(
            level=level,
            text=heading["text"],
            page_number=heading["page_number"],
            font_size=heading.get("font_size", 0.0),
            is_bold=heading.get("is_bold", False),
            bbox=heading.get("bbox", [0.0, 0.0, 0.0, 0.0]),
            metadata={"original_level": heading.get("level")},
        )

        # Attach text snippet from the page.
        page = page_index.get(heading["page_number"], {})
        node.text_snippet = _extract_snippet(page.get("raw_text", ""), heading["text"])

        stack[-1].add_child(node)
        stack.append(node)

    # Distribute tables, images, and bullets to the nearest parent.
    _attach_page_content(root, pages, page_index)

    return root


# ── Attachment helpers ─────────────────────────────────────────────────────────

def _attach_page_content(
    root: HierarchyNode,
    pages: list[dict],
    page_index: dict[int, dict],
) -> None:
    """Walk the tree depth-first and attach tables/images/bullets."""
    # Build a flat map: page_number → list of nodes whose page == that number.
    page_to_nodes: dict[int, list[HierarchyNode]] = {}
    _collect_nodes(root, page_to_nodes)

    for page in pages:
        pnum = page["page_number"]
        nodes_on_page = page_to_nodes.get(pnum, [])

        # Use the deepest node on the page as the attachment point, or root.
        target = nodes_on_page[-1] if nodes_on_page else root

        for tbl in page.get("tables", []):
            target.tables.append(tbl)

        for img in page.get("images", []):
            target.images.append(img)


def _collect_nodes(
    node: HierarchyNode,
    mapping: dict[int, list[HierarchyNode]],
) -> None:
    """Depth-first traversal to build page_number → node list."""
    if node.level != "root":
        mapping.setdefault(node.page_number, []).append(node)
    for child in node.children:
        _collect_nodes(child, mapping)


# ── Utility helpers ────────────────────────────────────────────────────────────

def _node_rank(node: HierarchyNode) -> int:
    if hasattr(node, "_rank_override"):
        return node._rank_override  # type: ignore[attr-defined]
    return LEVEL_RANK.get(node.level, 99)


def _extract_snippet(raw_text: str, heading_text: str, max_chars: int = 300) -> str:
    """Return up to *max_chars* of body text following *heading_text* in *raw_text*."""
    if not raw_text or not heading_text:
        return ""
    idx = raw_text.find(heading_text)
    if idx == -1:
        return raw_text[:max_chars].strip()
    start = idx + len(heading_text)
    return raw_text[start: start + max_chars].strip()


# ── Tree serialisation helpers ─────────────────────────────────────────────────

def tree_to_dict(root: HierarchyNode) -> dict:
    """Serialise the full tree, unwrapping the virtual root."""
    return {
        "total_pages": root.metadata.get("total_pages", 0),
        "children": [c.to_dict() for c in root.children],
    }


def tree_to_outline(root: HierarchyNode) -> str:
    """Return a human-readable indented outline string."""
    lines: list[str] = []
    for child in root.children:
        lines.append(child.to_outline(indent=0))
    return "\n".join(lines)
