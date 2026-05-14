"""
SearchResult — the final output of the Tree Search Retrieval Engine.

Consumed by Step 6 (Page Fetcher / Answer Generator).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tree_search.models.search_node import SearchNode


@dataclass
class SearchResult:
    query: str
    search_path: list[str]         # human-readable traversal breadcrumbs
    selected_nodes: list[SearchNode]
    reasoning: str                 # LLM or rule-based explanation
    confidence: float              # 0.0–1.0
    page_range: dict[str, int]     # {"start": N, "end": M} — union of all selected
    search_stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query":          self.query,
            "search_path":    self.search_path,
            "selected_nodes": [n.to_dict() for n in self.selected_nodes],
            "page_range":     self.page_range,
            "confidence":     round(self.confidence, 4),
            "reasoning":      self.reasoning,
            "search_stats":   self.search_stats,
        }

    @property
    def pages(self) -> list[int]:
        """Return flat sorted list of all pages covered by selected nodes."""
        pages: set[int] = set()
        for node in self.selected_nodes:
            pages.update(range(node.start_page, node.end_page + 1))
        return sorted(pages)

    @staticmethod
    def empty(query: str) -> "SearchResult":
        return SearchResult(
            query=query,
            search_path=[],
            selected_nodes=[],
            reasoning="No matching nodes found in the document tree.",
            confidence=0.0,
            page_range={"start": 0, "end": 0},
            search_stats={"nodes_visited": 0},
        )
