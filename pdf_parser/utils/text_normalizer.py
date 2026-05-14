"""Normalise PyMuPDF raw_text — merge wrapped lines into coherent paragraphs.

Why
───
PyMuPDF's ``page.get_text("text")`` keeps the layout's column-boundary line
breaks. A multi-column letter dumps as::

    I am happy to report that we
    had a good year with strong
    performance across multiple
    parameters.

The QA engine then feeds these fragments to the LLM, which ends up answering
from broken evidence ("had a good yea r" was a real example we saw) and
sometimes hallucinating to fill the gaps.

This module joins lines that are clearly mid-sentence wraps while preserving
intentional structure: bullets, headings, table-like rows, and sentence-end
breaks all stay broken.

Behaviour
─────────
* **Joined**: a non-empty line that doesn't end with sentence-terminating
  punctuation (.!?:;) AND the next non-empty line starts with a lowercase
  letter or a continuation token (a connector word, a digit, etc.).
* **Dehyphenated**: ``yea-\nr`` and ``yea\nr`` (mid-word break) → ``year``.
* **Preserved**:
    - Lines starting with bullet markers (•, ▪, ●, *).
    - Lines starting with numbered list markers (``1.``, ``2)``, ``a.``).
    - All-caps short lines (likely headings).
    - Empty lines (paragraph separators).
    - Tabular-looking lines (multiple ``\\t`` or large run of digits/spaces).
"""

from __future__ import annotations

import re

# Lines that look like list markers — keep them as separate items.
_BULLET_LINE_RE = re.compile(r"^\s*[•▪●▫◦▸▹‣⁃]\s+")
_NUMBERED_LINE_RE = re.compile(r"^\s*(?:\(?\d+[\.\)]|[a-z][\.\)]|[ivxIVX]+\.)\s+")

# A line that ends with sentence-final punctuation should stay broken.
_SENTENCE_END_RE = re.compile(r"[.!?;:][\"')\]]?\s*$")

# A short all-caps line is likely a heading — don't glue.
_HEADING_RE = re.compile(r"^[A-Z0-9\s\-:&,()/]{2,}$")

# Tab-rich or digit-rich lines look tabular — leave them alone.
_TABULAR_RE = re.compile(r"\t.*\t|^\s*\d[\d,.\s]{6,}$")

# Mid-word hyphen at line end: "yea-\nr" or "infor-\nmation".
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z])-\n([A-Za-z])")


def normalize_paragraphs(text: str) -> str:
    """Return ``text`` with column-wrap line breaks merged into paragraphs.

    Empty input → empty string. Non-string input is coerced to str.
    """
    if not text:
        return ""
    s = str(text)

    # 1. Dehyphenate explicit mid-word hyphen wraps (handle this first).
    s = _HYPHEN_WRAP_RE.sub(r"\1\2", s)

    lines = s.split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        rstripped = line.rstrip()

        # Empty / whitespace-only → keep break
        if not rstripped.strip():
            out.append("")
            i += 1
            continue

        # Line that should stay broken on its own.
        if _is_structural(rstripped):
            out.append(rstripped)
            i += 1
            continue

        # Greedy join: keep absorbing the next line into this one while it
        # looks like a continuation.
        merged = rstripped
        j = i + 1
        while j < n:
            nxt = lines[j].rstrip()
            if not nxt.strip():
                break
            if _is_structural(nxt):
                break
            # Don't glue if the previous line ended with sentence-final punctuation.
            if _SENTENCE_END_RE.search(merged):
                break
            # Continuation if next starts with lowercase OR a digit/connector.
            # Always join with a single space — the explicit hyphen-wrap
            # pre-pass at the top of normalize_paragraphs() handles real
            # mid-word splits; ordinary line wraps just need a space.
            head = nxt.lstrip()
            first = head[:1]
            if first.islower() or first.isdigit() or first in ",-—–":
                merged = merged + " " + head
                j += 1
                continue
            # Capitalised continuation — likely a new sentence; stop.
            break

        out.append(merged)
        i = j

    return "\n".join(out)


def _is_structural(line: str) -> bool:
    """Lines we never glue across: bullets, numbered, headings, tabular."""
    stripped = line.lstrip()
    if not stripped:
        return False
    if _BULLET_LINE_RE.match(stripped) or _NUMBERED_LINE_RE.match(stripped):
        return True
    if _HEADING_RE.fullmatch(stripped) and len(stripped.split()) <= 8:
        return True
    if _TABULAR_RE.search(line):
        return True
    return False
