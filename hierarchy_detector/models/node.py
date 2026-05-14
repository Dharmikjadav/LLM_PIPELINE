"""
HierarchyNode — the core tree node for the document hierarchy.

Each node represents one structural element of the document:
  title → chapter → subchapter → section → subsection → bullet

Tables and images are attached to their nearest parent node rather than
living as separate tree levels so the tree stays readable.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


# Canonical level ordering — lower number = higher in hierarchy.
LEVEL_RANK: dict[str, int] = {
    "title":      0,
    "chapter":    1,
    "subchapter": 2,
    "section":    3,
    "subsection": 4,
    "bullet":     5,
    "table":      6,
}

ALL_LEVELS = list(LEVEL_RANK.keys())


@dataclass
class HierarchyNode:
    node_id: str
    level: str                      # one of LEVEL_RANK keys
    text: str
    page_number: int
    font_size: float
    is_bold: bool
    bbox: list[float]               # [x0, y0, x1, y1]
    children: list["HierarchyNode"] = field(default_factory=list)
    tables: list[dict[str, Any]] = field(default_factory=list)
    images: list[dict[str, Any]] = field(default_factory=list)
    text_snippet: str = ""          # first ~300 chars of body text under this node
    metadata: dict[str, Any] = field(default_factory=dict)

    # ── Convenience ────────────────────────────────────────────────────────────

    @property
    def rank(self) -> int:
        return LEVEL_RANK.get(self.level, 99)

    def add_child(self, child: "HierarchyNode") -> None:
        self.children.append(child)

    # ── Serialisation ──────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "level": self.level,
            "text": self.text,
            "page_number": self.page_number,
            "font_size": self.font_size,
            "is_bold": self.is_bold,
            "bbox": self.bbox,
            "text_snippet": self.text_snippet,
            "tables": self.tables,
            "images": self.images,
            "metadata": self.metadata,
            "children": [c.to_dict() for c in self.children],
        }

    def to_outline(self, indent: int = 0) -> str:
        """Return a human-readable indented tree outline string."""
        prefix = "    " * indent + ("├── " if indent > 0 else "")
        lines = [f"{prefix}[{self.level.upper()}] {self.text}  (p.{self.page_number})"]
        for child in self.children:
            lines.append(child.to_outline(indent + 1))
        return "\n".join(lines)

    # ── Factory ────────────────────────────────────────────────────────────────

    @staticmethod
    def make(
        level: str,
        text: str,
        page_number: int,
        font_size: float = 0.0,
        is_bold: bool = False,
        bbox: list[float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "HierarchyNode":
        return HierarchyNode(
            node_id=str(uuid.uuid4()),
            level=level,
            text=text,
            page_number=page_number,
            font_size=font_size,
            is_bold=is_bold,
            bbox=bbox or [0.0, 0.0, 0.0, 0.0],
            metadata=metadata or {},
        )
