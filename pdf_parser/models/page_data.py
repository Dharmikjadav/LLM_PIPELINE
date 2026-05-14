"""
Canonical data model for a single parsed PDF page.
Every extractor produces instances of these dataclasses; the orchestrator
assembles them into PageData and serialises to JSON via to_dict().
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LayoutBlock:
    block_type: str        # "text" | "image"
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    font_size: float
    font_name: str
    is_bold: bool
    column: int            # 0-based column index detected by gap analysis

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_type": self.block_type,
            "bbox": [self.x0, self.y0, self.x1, self.y1],
            "text": self.text,
            "font_size": self.font_size,
            "font_name": self.font_name,
            "is_bold": self.is_bold,
            "column": self.column,
        }


@dataclass
class Heading:
    level: int             # 1 = H1 (largest), 2 = H2, 3 = H3
    text: str
    font_size: float
    is_bold: bool
    bbox: list[float]      # [x0, y0, x1, y1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "text": self.text,
            "font_size": self.font_size,
            "is_bold": self.is_bold,
            "bbox": self.bbox,
        }


@dataclass
class TableData:
    headers: list[str]
    rows: list[list[str]]
    bbox: list[float]      # [x0, y0, x1, y1]
    page_number: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "headers": self.headers,
            "rows": self.rows,
            "bbox": self.bbox,
            "page_number": self.page_number,
        }


@dataclass
class ImageData:
    path: str              # absolute path to the saved image file
    bbox: list[float]      # [x0, y0, x1, y1] in PDF points
    width: int             # pixel width of saved image
    height: int            # pixel height of saved image
    index: int             # 0-based image index on the page

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "bbox": self.bbox,
            "width": self.width,
            "height": self.height,
            "index": self.index,
        }


@dataclass
class PageData:
    page_number: int
    raw_text: str
    headings: list[Heading] = field(default_factory=list)
    tables: list[TableData] = field(default_factory=list)
    images: list[ImageData] = field(default_factory=list)
    # Bullet groups detected on the page. Each entry:
    #   {"marker": str, "section": str, "points": [str, ...]}
    # See pdf_parser.extractors.bullet_extractor.
    bullets: list[dict[str, Any]] = field(default_factory=list)
    layout: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        layout_serialisable = dict(self.layout)
        if "blocks" in layout_serialisable:
            layout_serialisable["blocks"] = [
                b.to_dict() if isinstance(b, LayoutBlock) else b
                for b in layout_serialisable["blocks"]
            ]
        # header_region and footer_region are plain dicts already
        return {
            "page_number": self.page_number,
            "raw_text": self.raw_text,
            "headings": [h.to_dict() for h in self.headings],
            "tables": [t.to_dict() for t in self.tables],
            "images": [i.to_dict() for i in self.images],
            "bullets": self.bullets,
            "layout": layout_serialisable,
            "metadata": self.metadata,
        }
