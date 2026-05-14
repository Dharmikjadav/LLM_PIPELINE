"""
SearchNode — a normalised, search-ready view of a tree index node.

Accepts nodes from EITHER Step-2 (hierarchy.json) OR Step-3 (tree_index.json)
by normalising the differing field names at load time.

Step-2 hierarchy.json  →  text, text_snippet, page_number
Step-3 tree_index.json →  title, summary, start_page, end_page, node_id (structured)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SearchNode:
    node_id: str
    title: str
    summary: str
    level: str                 # title | chapter | subchapter | section | subsection
    start_page: int
    end_page: int
    score: float = 0.0         # filled by scorer.py
    score_breakdown: dict[str, float] = field(default_factory=dict)
    children: list["SearchNode"] = field(default_factory=list)
    tables: list[dict] = field(default_factory=list)
    images: list[dict] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    depth: int = 0             # distance from root (0 = top level)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id":   self.node_id,
            "title":     self.title,
            "level":     self.level,
            "start_page": self.start_page,
            "end_page":  self.end_page,
            "summary":   self.summary[:200] if self.summary else "",
            "score":     round(self.score, 4),
            "score_breakdown": {k: round(v, 4) for k, v in self.score_breakdown.items()},
            "has_children": len(self.children) > 0,
            "has_tables":   len(self.tables) > 0,
            "depth":     self.depth,
        }

    @staticmethod
    def from_raw(raw: dict, depth: int = 0) -> "SearchNode":
        """Build a SearchNode from either hierarchy.json or tree_index.json node."""
        # Normalise differing field names.
        title = (raw.get("title") or raw.get("text") or "").strip()
        summary = (raw.get("summary") or raw.get("text_snippet") or "").strip()
        start = raw.get("start_page") or raw.get("page_number") or 1
        end = raw.get("end_page") or start
        node_id = str(raw.get("node_id", ""))

        children_raw = raw.get("children", [])
        children = [SearchNode.from_raw(c, depth + 1) for c in children_raw]

        return SearchNode(
            node_id=node_id,
            title=title,
            summary=summary,
            level=raw.get("level", "chapter"),
            start_page=int(start),
            end_page=int(end),
            children=children,
            tables=raw.get("tables", []),
            images=raw.get("images", []),
            metadata=raw.get("metadata", {}),
            depth=depth,
        )
