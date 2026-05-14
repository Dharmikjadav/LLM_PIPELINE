"""Repair the ``J``-for-``₹`` glyph artifact found in MS-Word-generated PDFs.

When Microsoft Word exports a PDF with the rupee sign (``₹``) and the
font's mapping table is broken, ``pdftotext`` and ``pymupdf.get_text()``
sometimes emit a literal capital ``J`` in place of ``₹``. The result is
financial prose like::

    Net revenue grew to J 1,234 Cr in FY24.
    Total expenses: J(2,345.6 Mn)

Downstream KPI extraction silently mis-parses these because none of the
currency tokens in :data:`kpi_engine.normalizer._CURRENCY_TOKENS` cover
``J``, so the value is read but the currency drops to ``None``.

This module exposes a single function, :func:`fix_rupee_glyphs`, that
restores the rupee sign in-place. It uses one regex with anchors that
must reject ordinary names ("Jagdish", "Rajiv J. Patel", "J&K") so the
fix never corrupts text outside numeric contexts.

The function is deliberately idempotent: calling it twice produces the
same result as calling it once, so it is safe to wire into the pipeline
after :func:`pdf_parser.utils.text_normalizer.normalize_paragraphs`.
"""

from __future__ import annotations

import re

# ─── Anchored regex ──────────────────────────────────────────────────────────
#   Lookbehind  (?<![A-Za-z&])  → reject if preceded by a letter or ``&``.
#                                 Stops "Rajiv J", "Jagdish", "J&K".
#   Body        J                → the literal glyph we want to repair.
#   Lookahead   one of:
#       \s?\(?-?\s?\d            → a number, optionally inside parens with a
#                                  minus sign, optionally space-separated.
#                                  Catches "J 1,234", "J(2,345)", "J -50".
#       \s?(?:Cr|cr|Crore|...)   → a magnitude unit directly after J. Catches
#                                  the rare "J Crore" / "J Million" forms.
_J_RUPEE_RE = re.compile(
    r"(?<![A-Za-z&])J(?=\s?\(?-?\s?\d|\s?(?:Cr|cr|Crore|crore|Lakh|lakh|Mn|mn|Million|million|Bn|bn|Billion|billion))",
)


def fix_rupee_glyphs(text: str) -> str:
    """Replace the corrupted ``J`` glyph with ``₹`` where it stands for rupees.

    Args:
        text: A raw page-text string from PyMuPDF or pdftotext.

    Returns:
        The same string with currency-context ``J``s replaced by ``₹``.
        Idempotent: ``fix_rupee_glyphs(fix_rupee_glyphs(s)) == fix_rupee_glyphs(s)``.
    """
    if not text or "J" not in text:
        return text
    return _J_RUPEE_RE.sub("₹", text)
