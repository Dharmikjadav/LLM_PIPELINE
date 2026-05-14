"""
Detects whether a PDF is a native-digital document, a scanned image PDF,
or a mix of the two.

Strategy: sample pages evenly and count how many are below
``_LOW_CHAR_THRESHOLD`` characters. The doc-level verdict is based on
*page count*, not character average — so a 5-page scanned cover spliced
onto 290 digital pages is correctly classified as "mixed" rather than
masked by averaging.

OCR was removed from the pipeline — this verdict is purely informational
now (the parser will still extract whatever digital text exists; sparse
pages simply have empty text).
"""

from __future__ import annotations

import fitz  # PyMuPDF

from pdf_parser import config


# Fraction of sampled pages that must be below the char threshold for the
# whole document to be flagged as "scanned". Below this, but >0, it's "mixed".
_SCANNED_MAJORITY = 0.50

# A page with fewer than this many characters of selectable text is flagged
# as low-char (likely scanned). Same value as the old OCR threshold so the
# classification stays consistent.
_LOW_CHAR_THRESHOLD = 20


def detect_pdf_type(pdf_path: str) -> dict:
    """Return a classification dict for the given PDF file.

    Returns:
        {
            "type":            "digital" | "scanned" | "mixed",
            "avg_chars_per_page": float,
            "total_pages":     int,
            "sample_size":     int,
            "scanned_pages":   int,   # NEW — count of low-char sampled pages
            "scanned_ratio":   float, # NEW — scanned_pages / sample_size
            "low_char_indices": list[int],  # NEW — 0-based; useful for verbose output
        }
    """
    doc = fitz.open(pdf_path)
    total_pages: int = doc.page_count

    # Build evenly-spaced sample indices.
    sample_size = min(config.PDF_TYPE_SAMPLE_PAGES, total_pages)
    if sample_size == 0:
        doc.close()
        return {"type": "digital", "avg_chars_per_page": 0.0,
                "total_pages": 0, "sample_size": 0,
                "scanned_pages": 0, "scanned_ratio": 0.0,
                "low_char_indices": []}

    step = max(1, total_pages // sample_size)
    indices = list(range(0, total_pages, step))[:sample_size]

    char_counts: list[int] = []
    low_char_indices: list[int] = []
    for idx in indices:
        page = doc.load_page(idx)
        chars = len(page.get_text("text").strip())
        char_counts.append(chars)
        if chars < _LOW_CHAR_THRESHOLD:
            low_char_indices.append(idx)

    doc.close()

    avg_chars = sum(char_counts) / len(char_counts)
    scanned_ratio = len(low_char_indices) / len(char_counts)

    if scanned_ratio >= _SCANNED_MAJORITY:
        pdf_type = "scanned"
    elif scanned_ratio > 0:
        pdf_type = "mixed"
    else:
        pdf_type = "digital"

    return {
        "type": pdf_type,
        "avg_chars_per_page": round(avg_chars, 2),
        "total_pages": total_pages,
        "sample_size": sample_size,
        "scanned_pages": len(low_char_indices),
        "scanned_ratio": round(scanned_ratio, 3),
        "low_char_indices": low_char_indices,
    }
