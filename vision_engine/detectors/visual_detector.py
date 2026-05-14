"""
Rule-based visual type classifier.

Runs before the vision model — costs nothing and provides a prompt hint that
improves LLM accuracy. The LLM is free to override the detected type in its
structured response.
"""

from __future__ import annotations

import re

from vision_engine import config

VISUAL_TYPES: tuple[str, ...] = (
    "bar_chart", "line_chart", "pie_chart", "scatter_chart",
    "table_image", "diagram", "infographic", "photo",
    "logo", "screenshot", "signature", "unknown",
)

# Human-readable hints injected into LLM prompts.
_HINTS: dict[str, str] = {
    "bar_chart":    "This appears to be a bar chart from a financial document.",
    "line_chart":   "This appears to be a line chart showing trends over time.",
    "pie_chart":    "This appears to be a pie or donut chart showing proportions.",
    "scatter_chart": "This appears to be a scatter plot.",
    "table_image":  "This appears to be a table embedded as an image.",
    "diagram":      "This appears to be a diagram or flow chart.",
    "infographic":  "This appears to be an infographic with text and visuals.",
    "photo":        "This is a photograph.",
    "logo":         "This appears to be a company logo or icon.",
    "screenshot":   "This appears to be a screenshot of a digital interface.",
    "signature":    "This appears to be a signature strip.",
    "unknown":      "This is an image from a financial document.",
}

# Keywords in OCR text that strongly suggest table layout.
_TABLE_PATTERNS = re.compile(
    r"(\b\d[\d,\.]+\s+\d[\d,\.]+\s+\d[\d,\.]+)"  # multiple numeric columns
    r"|(\|\s*\w)"                                   # pipe-separated cells
    r"|(^\s*\w[\w\s]+\s{3,}\w[\w\s]+)",            # wide-spaced columns (tabular)
    re.MULTILINE,
)


def classify_no_ocr(width: int, height: int) -> str | None:
    """Return a confident visual type when dimensions alone are decisive.

    Used by the engine to skip PaddleOCR for visuals whose OCR text is
    almost never useful (logo, signature, tall portrait photo). Returns
    ``None`` when the OCR-text-based rules in :func:`classify_visual_type`
    might still change the outcome — caller should then run OCR."""
    if height <= 0 or width <= 0:
        return None
    if width <= config.LOGO_MAX_DIM and height <= config.LOGO_MAX_DIM:
        return "logo"
    aspect = width / height
    if aspect >= config.SIGNATURE_MIN_ASPECT and height < 80:
        return "signature"
    if aspect < 0.5:
        return "photo"
    return None


def classify_visual_type(
    image_path: str,
    width: int,
    height: int,
    ocr_text: str = "",
) -> str:
    """Classify the visual type using lightweight rules.

    Args:
        image_path: Absolute path to the image file (not read here — metadata only).
        width:      Image width in pixels.
        height:     Image height in pixels.
        ocr_text:   OCR text already extracted from the image (may be "").

    Returns:
        One of the VISUAL_TYPES strings.
    """
    aspect = width / height if height > 0 else 1.0

    # ── Size-based rules ───────────────────────────────────────────────────────

    # Very small images: almost certainly a logo, icon, or signature artifact.
    if width <= config.LOGO_MAX_DIM and height <= config.LOGO_MAX_DIM:
        return "logo"

    # Very wide and short strip → signature line.
    if aspect >= config.SIGNATURE_MIN_ASPECT and height < 80:
        return "signature"

    # ── OCR-text-based rules ───────────────────────────────────────────────────

    if ocr_text:
        text_len = len(ocr_text.strip())

        # Lots of text in a tabular pattern → table embedded as image.
        if text_len >= config.TEXT_HEAVY_MIN_CHARS and _TABLE_PATTERNS.search(ocr_text):
            return "table_image"

        # Dense text but no table pattern → infographic.
        if text_len >= config.TEXT_HEAVY_MIN_CHARS * 2:
            return "infographic"

    # ── Aspect-ratio heuristics ────────────────────────────────────────────────
    # Charts tend to be landscape (wider than tall).
    # Portraits tend to be photos or diagrams.

    if 0.8 <= aspect <= 2.5:
        # Could be a chart — let the LLM decide bar vs line vs pie.
        return "unknown"

    if aspect > 2.5:
        # Very wide: likely a bar chart or timeline.
        return "bar_chart"

    # Tall and narrow: likely a photo or diagram.
    if aspect < 0.5:
        return "photo"

    return "unknown"


def get_visual_hint(visual_type: str) -> str:
    """Return a one-sentence hint string for the given visual type."""
    return _HINTS.get(visual_type, _HINTS["unknown"])
