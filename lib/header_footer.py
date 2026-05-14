"""
Detect and strip running headers/footers from PDF page text.

Why this matters
────────────────
Running headers like ``"Sun Pharma Annual Report 2020-21    55"`` appear at
the top or bottom of nearly every page. Without removal they:
  - contaminate node summaries built by ``tree_index/summarizer.py``
  - inflate keyword counts in ``tree_search/page_scanner.py``
  - waste the QA evidence budget in ``qa_engine``
  - produce nonsense node titles like ``"55 Annual Report 2020-21"``

This module collects the first/last few lines of every page in the document,
finds lines that recur on at least ``min_repeat_ratio`` of pages, and lets
callers strip those lines out before persistence.

The detection is purely text-based — no LLM, no regex per-document tuning.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable


# How many lines to inspect at the top and bottom of each page when looking
# for repeating boilerplate. 3 is a safe upper bound for "header line +
# subheader + thin separator".
LINES_PER_END = 3

# Lines must be at least this long to count as a header/footer candidate —
# very short fragments like "5" page numbers are detected separately so we
# don't strip every numeric line in the body.
MIN_LINE_LEN_FOR_RECURRENCE = 6

# Default fraction of pages a line must appear on to be considered boilerplate.
DEFAULT_MIN_REPEAT_RATIO = 0.30


def _normalize_line(line: str) -> str:
    """Trim whitespace and lowercase for stable comparison."""
    return " ".join(line.split()).lower()


def _is_pure_page_number(line: str) -> bool:
    """``"42"`` / ``"Page 42"`` / ``"42 of 304"`` style lines."""
    s = line.strip().lower()
    if not s:
        return False
    if s.isdigit():
        return True
    if s.startswith("page "):
        return s.replace("page ", "").strip().isdigit()
    if " of " in s:
        parts = s.split(" of ", 1)
        return all(p.strip().isdigit() for p in parts)
    return False


def detect_running_lines(
    page_texts: Iterable[str],
    min_repeat_ratio: float = DEFAULT_MIN_REPEAT_RATIO,
    lines_per_end: int = LINES_PER_END,
) -> set[str]:
    """Return the set of normalized lines that recur as headers/footers.

    Args:
        page_texts:       Iterable of per-page raw text strings.
        min_repeat_ratio: Fraction of pages on which a line must appear
                          (top OR bottom region) to qualify.
        lines_per_end:    How many lines from the top and the bottom of
                          each page to consider.

    Returns:
        A set of normalized line strings to strip from each page.
    """
    pages = [p or "" for p in page_texts]
    n_pages = len(pages)
    if n_pages < 4:
        # Too few pages for stable repetition detection — skip stripping.
        return set()

    counts: Counter = Counter()
    for raw in pages:
        # Use the same paragraph rules as text_extractor so blank lines
        # don't shift the "first 3 lines" target.
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if not lines:
            continue
        ends: list[str] = []
        ends.extend(lines[:lines_per_end])
        ends.extend(lines[-lines_per_end:])
        # Deduplicate within a single page so a 3-line header on a 1-line
        # page (which becomes both header and footer) doesn't double-count.
        for line in set(ends):
            norm = _normalize_line(line)
            if len(norm) >= MIN_LINE_LEN_FOR_RECURRENCE:
                counts[norm] += 1

    threshold = max(2, int(min_repeat_ratio * n_pages))
    banned: set[str] = {ln for ln, c in counts.items() if c >= threshold}

    # Always strip pure page numbers when they sit at top/bottom (they are
    # too short to pass the recurrence threshold but very pollutive).
    banned.add("__PAGE_NUMBER__")  # sentinel for the stripper
    return banned


def strip_running_lines(raw_text: str, banned: set[str]) -> str:
    """Remove any line whose normalized form is in ``banned`` (or is a
    pure page-number line) from ``raw_text``."""
    if not raw_text:
        return raw_text
    if not banned and not _PAGE_NUMBER_FALLBACK:
        return raw_text

    out_lines: list[str] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            out_lines.append(line)
            continue
        norm = _normalize_line(stripped)
        if norm in banned:
            continue
        if _is_pure_page_number(stripped):
            continue
        out_lines.append(line)
    return "\n".join(out_lines)


# Toggle in tests if you want to disable the page-number heuristic.
_PAGE_NUMBER_FALLBACK = True


def strip_pages(
    page_texts: list[str],
    min_repeat_ratio: float = DEFAULT_MIN_REPEAT_RATIO,
) -> tuple[list[str], set[str]]:
    """Convenience: detect + strip in one call. Returns (cleaned, banned)."""
    banned = detect_running_lines(page_texts, min_repeat_ratio=min_repeat_ratio)
    cleaned = [strip_running_lines(p, banned) for p in page_texts]
    return cleaned, banned
