"""
Layout analysis for a single PyMuPDF page.

Extracts typed LayoutBlocks with font metrics, assigns column indices,
identifies header/footer zones, and detects headings using font-size
outlier analysis, bold detection, and ALL-CAPS heuristics.
"""

from __future__ import annotations

import statistics
from typing import Any

import fitz  # PyMuPDF

from pdf_parser import config
from pdf_parser.models.page_data import Heading, LayoutBlock


# ── Internal helpers ───────────────────────────────────────────────────────────

def _is_bold(flags: int) -> bool:
    """PyMuPDF encodes bold as bit 4 (value 16) of the span flags integer."""
    return bool(flags & 16)


def _assign_columns(blocks: list[LayoutBlock], page_width: float) -> None:
    """Mutate each block's .column field using a simple x-gap clustering.

    Blocks are sorted by their left edge (x0), then split wherever the gap
    between consecutive x0 values exceeds LAYOUT_COLUMN_GAP_THRESHOLD.
    """
    if not blocks:
        return
    sorted_blocks = sorted(blocks, key=lambda b: b.x0)
    col = 0
    prev_x0 = sorted_blocks[0].x0
    col_map: dict[int, int] = {id(sorted_blocks[0]): 0}

    for blk in sorted_blocks[1:]:
        if blk.x0 - prev_x0 > config.LAYOUT_COLUMN_GAP_THRESHOLD:
            col += 1
        col_map[id(blk)] = col
        prev_x0 = blk.x0

    for blk in blocks:
        blk.column = col_map[id(blk)]


def _zone_blocks(
    blocks: list[LayoutBlock],
    page_height: float,
    zone: str,
) -> list[dict[str, Any]]:
    """Return plain-dict representations of blocks inside a header or footer zone."""
    if zone == "header":
        threshold = page_height * config.LAYOUT_HEADER_ZONE_FRACTION
        in_zone = lambda b: b.y1 <= threshold  # noqa: E731
    else:
        threshold = page_height * (1.0 - config.LAYOUT_FOOTER_ZONE_FRACTION)
        in_zone = lambda b: b.y0 >= threshold  # noqa: E731

    return [b.to_dict() for b in blocks if b.block_type == "text" and in_zone(b)]


# ── Public API ─────────────────────────────────────────────────────────────────

def extract_layout(page: fitz.Page) -> dict[str, Any]:
    """Analyse the layout of *page* and return a structured dict.

    Returns:
        {
            "blocks": list[LayoutBlock],
            "column_count": int,
            "header_region": list[dict],
            "footer_region": list[dict],
            "page_width": float,
            "page_height": float,
        }
    """
    page_rect = page.rect
    page_width = page_rect.width
    page_height = page_rect.height

    raw_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
    blocks: list[LayoutBlock] = []

    for raw_block in raw_dict.get("blocks", []):
        btype = raw_block.get("type", 0)

        if btype == 1:
            # Image block — record position but no text/font info.
            bbox = raw_block.get("bbox", [0, 0, 0, 0])
            blocks.append(LayoutBlock(
                block_type="image",
                x0=bbox[0], y0=bbox[1], x1=bbox[2], y1=bbox[3],
                text="",
                font_size=0.0,
                font_name="",
                is_bold=False,
                column=0,
            ))
            continue

        # Text block: aggregate all spans to find dominant font.
        block_text_parts: list[str] = []
        span_sizes: list[float] = []
        span_names: list[str] = []
        span_bolds: list[bool] = []
        bbox = raw_block.get("bbox", [0, 0, 0, 0])

        for line in raw_block.get("lines", []):
            for span in line.get("spans", []):
                span_text = span.get("text", "").strip()
                if span_text:
                    block_text_parts.append(span_text)
                    span_sizes.append(span.get("size", 0.0))
                    span_names.append(span.get("font", ""))
                    span_bolds.append(_is_bold(span.get("flags", 0)))

        if not block_text_parts:
            continue

        dominant_size = max(span_sizes) if span_sizes else 0.0
        dominant_name = span_names[span_sizes.index(dominant_size)] if span_names else ""
        dominant_bold = any(span_bolds)
        block_text = " ".join(block_text_parts)

        blocks.append(LayoutBlock(
            block_type="text",
            x0=bbox[0], y0=bbox[1], x1=bbox[2], y1=bbox[3],
            text=block_text,
            font_size=dominant_size,
            font_name=dominant_name,
            is_bold=dominant_bold,
            column=0,
        ))

    _assign_columns(blocks, page_width)

    text_blocks = [b for b in blocks if b.block_type == "text"]
    column_count = max((b.column for b in text_blocks), default=0) + 1 if text_blocks else 1

    return {
        "blocks": blocks,
        "column_count": column_count,
        "header_region": _zone_blocks(blocks, page_height, "header"),
        "footer_region": _zone_blocks(blocks, page_height, "footer"),
        "page_width": page_width,
        "page_height": page_height,
    }


def detect_headings(layout: dict[str, Any]) -> list[Heading]:
    """Infer headings from layout blocks using font-size outliers and bold/caps heuristics.

    Args:
        layout: The dict returned by extract_layout().

    Returns:
        Ordered list of Heading objects (top-to-bottom page order).
    """
    text_blocks = [
        b for b in layout.get("blocks", [])
        if b.block_type == "text" and b.font_size >= config.HEADING_MIN_FONT_SIZE
    ]
    if not text_blocks:
        return []

    all_sizes = [b.font_size for b in text_blocks]

    # Fall back gracefully when there is too little variance for stdev.
    try:
        mean_size = statistics.mean(all_sizes)
        stdev_size = statistics.stdev(all_sizes) if len(all_sizes) > 1 else 0.0
    except statistics.StatisticsError:
        mean_size = all_sizes[0] if all_sizes else 0.0
        stdev_size = 0.0

    body_size = mean_size
    size_threshold = mean_size + config.HEADING_SIZE_STDEV_MULTIPLIER * stdev_size

    candidates: list[LayoutBlock] = []
    seen_texts: set[str] = set()

    for blk in text_blocks:
        normalised = blk.text.strip()
        if not normalised or normalised in seen_texts:
            continue

        is_size_outlier = blk.font_size >= size_threshold
        is_bold_large = blk.is_bold and blk.font_size > body_size
        words = normalised.split()
        is_allcaps = (
            normalised == normalised.upper()
            and normalised.replace(" ", "").isalpha()
            and len(words) <= config.HEADING_ALLCAPS_MAX_WORDS
        )

        if is_size_outlier or is_bold_large or is_allcaps:
            candidates.append(blk)
            seen_texts.add(normalised)

    if not candidates:
        return []

    # Rank unique font sizes to assign H1/H2/H3 levels.
    unique_sizes = sorted({b.font_size for b in candidates}, reverse=True)
    size_to_level: dict[float, int] = {
        sz: min(i + 1, config.HEADING_MAX_LEVELS)
        for i, sz in enumerate(unique_sizes)
    }

    # Return in top-to-bottom page order (sorted by y0).
    candidates.sort(key=lambda b: b.y0)

    return [
        Heading(
            level=size_to_level[blk.font_size],
            text=blk.text.strip(),
            font_size=blk.font_size,
            is_bold=blk.is_bold,
            bbox=[blk.x0, blk.y0, blk.x1, blk.y1],
        )
        for blk in candidates
    ]
