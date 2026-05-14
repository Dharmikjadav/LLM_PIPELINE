"""
Bullet and numbered-list extractor.

Detects common list patterns inside raw page text and returns them as
lightweight dicts that the tree builder can attach to the nearest parent node.

Supported patterns:
  •  Unicode bullet                     •  item
  -  Dash bullet                        -  item
  *  Asterisk bullet                    *  item
  →  Arrow bullets                      →  item
  ▪  Square/triangle bullets
  1. Numbered (period)                  1. item
  1) Numbered (paren)                   1) item
  (a) Lettered paren                    (a) item
  a. Lettered period                    a. item
"""

from __future__ import annotations

import re

# Each pattern: (compiled regex, list_type label)
_PATTERNS: list[tuple[re.Pattern, str]] = [
    # Unicode bullets
    (re.compile(r"^[\s]*[•·▪▸▹►◦‣⁃]\s+(.+)$", re.MULTILINE), "bullet"),
    # Dash / asterisk
    (re.compile(r"^[\s]*[-–—*]\s{1,3}(.+)$", re.MULTILINE), "bullet"),
    # Arrow
    (re.compile(r"^[\s]*[→⇒➤➜➢]\s+(.+)$", re.MULTILINE), "bullet"),
    # Numbered: 1. or 1)
    (re.compile(r"^[\s]*\d{1,3}[.)]\s+(.+)$", re.MULTILINE), "numbered"),
    # Lettered: (a) or a.
    (re.compile(r"^[\s]*(?:\([a-zA-Z]\)|[a-zA-Z]\.)\s+(.+)$", re.MULTILINE), "lettered"),
]

_MIN_BULLET_LEN = 3    # ignore single-char noise
_MAX_BULLET_LEN = 400  # ignore paragraph-length lines


def extract_bullets(raw_text: str, page_number: int) -> list[dict]:
    """Return bullet/list items found in *raw_text*.

    Args:
        raw_text:    Plain text of a PDF page.
        page_number: Page number (stored in each returned dict).

    Returns:
        List of dicts:
            {"text": str, "list_type": "bullet"|"numbered"|"lettered",
             "page_number": int}
    """
    if not raw_text:
        return []

    seen: set[str] = set()
    results: list[dict] = []

    for pattern, list_type in _PATTERNS:
        for m in pattern.finditer(raw_text):
            text = m.group(1).strip()
            if _MIN_BULLET_LEN <= len(text) <= _MAX_BULLET_LEN and text not in seen:
                seen.add(text)
                results.append({
                    "text": text,
                    "list_type": list_type,
                    "page_number": page_number,
                })

    return results
