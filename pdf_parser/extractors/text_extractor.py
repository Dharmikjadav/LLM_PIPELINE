"""
Raw text extraction from a PyMuPDF page object.

Column-aware
────────────
``page.get_text("text")`` returns text in stream order, which is wrong on
multi-column PDFs (it interleaves columns). We instead pull blocks, cluster
them by x-midpoint into columns, and read each column top-to-bottom. The
single-column path is preserved as a fallback so the change never regresses
on simple PDFs.
"""

from __future__ import annotations

import re

import fitz  # PyMuPDF


# Minimum gap (in points) between column midpoints to call them distinct
# columns. ~1/8 of an A4 width works well across most layouts.
_DEFAULT_COLUMN_EPS_FRACTION = 0.08


def extract_text(page: fitz.Page) -> str:
    """Extract plain text from a digital PDF page.

    Detects multi-column layouts and reads each column top-to-bottom rather
    than interleaving them. Falls back to ``page.get_text("text")`` for
    single-column or block-less pages so the behaviour matches the legacy
    extractor on those documents.

    Args:
        page: An open fitz.Page object.

    Returns:
        Cleaned plain-text string (may be empty for image-only pages).
    """
    blocks = _safe_blocks(page)
    if blocks and _looks_multi_column(blocks, page.rect.width):
        raw = _read_columns(blocks, page.rect.width)
    else:
        raw = page.get_text("text") or ""

    # Collapse 3+ consecutive newlines → two newlines (paragraph break).
    cleaned = re.sub(r"\n{3,}", "\n\n", raw)
    return cleaned.strip()


# ── Internals ───────────────────────────────────────────────────────────────

def _safe_blocks(page: fitz.Page) -> list[tuple]:
    """Return block tuples, or empty list if PyMuPDF returns nothing useful.

    Each block is ``(x0, y0, x1, y1, text, block_no, block_type)``.
    """
    try:
        raw = page.get_text("blocks") or []
    except Exception:
        return []
    # Keep text-type blocks only (block_type == 0); drop image blocks (== 1).
    return [b for b in raw if len(b) >= 7 and b[6] == 0 and (b[4] or "").strip()]


def _looks_multi_column(blocks: list[tuple], page_width: float) -> bool:
    """True if blocks cluster into ≥2 distinct columns."""
    if len(blocks) < 4:
        return False
    eps = page_width * _DEFAULT_COLUMN_EPS_FRACTION
    cols = _cluster_by_x(blocks, eps=eps)
    if len(cols) < 2:
        return False
    # At least 2 columns must each hold ≥2 blocks — otherwise it's noise
    # (a margin annotation getting its own "column").
    populated = sum(1 for c in cols if len(c) >= 2)
    return populated >= 2


def _cluster_by_x(blocks: list[tuple], eps: float) -> list[list[tuple]]:
    """Cluster blocks by their x-midpoint. Returns columns left-to-right."""
    midpoints = sorted(((b[0] + b[2]) / 2.0, b) for b in blocks)
    cols: list[list[tuple]] = []
    current: list[tuple] = []
    last_mid: float | None = None
    for mid, blk in midpoints:
        if last_mid is None or abs(mid - last_mid) <= eps:
            current.append(blk)
        else:
            cols.append(current)
            current = [blk]
        last_mid = mid
    if current:
        cols.append(current)
    return cols


def _read_columns(blocks: list[tuple], page_width: float) -> str:
    """Read each column top-to-bottom; concatenate left-to-right."""
    eps = page_width * _DEFAULT_COLUMN_EPS_FRACTION
    cols = _cluster_by_x(blocks, eps=eps)
    parts: list[str] = []
    for col in cols:
        col.sort(key=lambda b: b[1])  # by y (top first)
        for blk in col:
            text = (blk[4] or "").strip()
            if text:
                parts.append(text)
    return "\n\n".join(parts)
