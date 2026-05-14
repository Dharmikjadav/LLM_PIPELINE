"""
IndexNode — the canonical tree index node for the PageIndex RAG system.

Final output schema (matches the user-specified format):
{
    "title":      "Revenue",
    "node_id":    "001.002",
    "level":      "section",
    "start_page": 10,
    "end_page":   15,
    "summary":    "Revenue details covering Q1 and Q2 performance.",
    "children":   [ ... ]
}

Additional fields (kept for downstream reasoning retrieval):
    tables, images, metadata
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class IndexNode:
    node_id: str               # structured ID e.g. "001", "001.002", "001.002.003"
    title: str                 # heading text
    level: str                 # title | chapter | subchapter | section | subsection
    start_page: int
    end_page: int
    summary: str               # 1-2 sentence summary (Ollama or fallback snippet)
    children: list["IndexNode"] = field(default_factory=list)
    tables: list[dict] = field(default_factory=list)
    images: list[dict] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to the target JSON schema."""
        return {
            "title": self.title,
            "node_id": self.node_id,
            "level": self.level,
            "start_page": self.start_page,
            "end_page": self.end_page,
            "summary": self.summary,
            "tables": self.tables,
            "images": self.images,
            "metadata": self.metadata,
            "children": [c.to_dict() for c in self.children],
        }

    def to_outline(self, indent: int = 0) -> str:
        pad = "    " * indent
        marker = "├── " if indent > 0 else ""
        lines = [
            f"{pad}{marker}[{self.node_id}] {self.title} "
            f"(p.{self.start_page}–{self.end_page})"
        ]
        for child in self.children:
            lines.append(child.to_outline(indent + 1))
        return "\n".join(lines)
