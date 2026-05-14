"""
PDF-level utilities for the Table Intelligence Engine.

Provides:
- detect_table_title  — find the nearest text line above a table bbox
- detect_units        — infer measurement units from title/header text
"""

from __future__ import annotations

import re
from typing import Any

import fitz  # PyMuPDF

from table_engine import config


# ── Title detection ────────────────────────────────────────────────────────────

def detect_table_title(fitz_page: fitz.Page, bbox: list[float]) -> str:
    """Return the nearest non-empty text line within TITLE_SEARCH_DISTANCE_PT above bbox.

    Args:
        fitz_page: Open fitz.Page for the current page.
        bbox:      [x0, y0, x1, y1] of the table in PDF points (top-left origin).

    Returns:
        Detected title string, or "" if nothing found.
    """
    table_top = bbox[1]
    search_top = max(0.0, table_top - config.TITLE_SEARCH_DISTANCE_PT)

    # fitz.Page.get_text("dict") returns blocks with bbox and lines.
    page_dict = fitz_page.get_text("dict")
    candidates: list[tuple[float, str]] = []  # (y_bottom, text)

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:  # 0 = text block
            continue
        for line in block.get("lines", []):
            line_bbox = line.get("bbox", [0, 0, 0, 0])
            y_bottom = line_bbox[3]
            # Must be above the table and within the search window.
            if search_top <= y_bottom <= table_top:
                text = " ".join(
                    span.get("text", "") for span in line.get("spans", [])
                ).strip()
                if text:
                    candidates.append((y_bottom, text))

    if not candidates:
        return ""
    # Return the line whose bottom is closest to the table top.
    candidates.sort(key=lambda t: t[0], reverse=True)
    return candidates[0][1]


# ── Units detection ────────────────────────────────────────────────────────────

_UNIT_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(usd|us\$)\s*(million|mn|m)\b", re.I), "USD Million"),
    (re.compile(r"\b(usd|us\$)\s*(billion|bn|b)\b", re.I), "USD Billion"),
    (re.compile(r"\binr\s*(million|mn|m)\b",          re.I), "INR Million"),
    (re.compile(r"\binr\s*(crore|cr)\b",              re.I), "INR Crore"),
    (re.compile(r"\binr\s*(lakh|lac)\b",              re.I), "INR Lakh"),
    (re.compile(r"\b(rs\.?|inr)\s*(million|mn|m)\b",  re.I), "INR Million"),
    (re.compile(r"\b(rs\.?|inr)\s*(crore|cr)\b",      re.I), "INR Crore"),
    (re.compile(r"\b(rs\.?|inr)\b",                   re.I), "INR"),
    (re.compile(r"\bmillion\b",                        re.I), "Million"),
    (re.compile(r"\bbillion\b",                        re.I), "Billion"),
    (re.compile(r"\bcrore\b",                          re.I), "INR Crore"),
    (re.compile(r"\blakh\b",                           re.I), "INR Lakh"),
    (re.compile(r"\b%\b|\bpercent\b|\bpercentage\b",   re.I), "%"),
]


def detect_units(title: str, header_text: str = "", snippet: str = "") -> str:
    """Infer the measurement unit from title/header context.

    Args:
        title:       Table title string.
        header_text: All header cell values joined as a single string.
        snippet:     Additional text context (e.g., text just above the title).

    Returns:
        Unit string like "INR Crore", "USD Million", "%", or "".
    """
    combined = f"{title} {header_text} {snippet}"
    for pattern, unit in _UNIT_PATTERNS:
        if pattern.search(combined):
            return unit
    return ""


