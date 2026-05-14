"""
Detect which PDF pages contain charts / images / diagrams.

Uses PyMuPDF heuristics:
- page.get_drawings() → vector paths (donut slices, bar segments, axes, lines)
- page.get_images()   → embedded raster images

A page is "visual" if either count clears its threshold. This is a fast
pre-filter (~1 second per 100 pages) that lets the vision engine skip
pure-text pages and avoid the LLM cost on them.

Optional second-stage filter
────────────────────────────
When ``pages_dir`` is supplied, a textless-page filter is applied:
- Pages with significant vector drawings ALWAYS pass — those are real
  charts (donut, pie, bar) regardless of surrounding text.
- Pages with embedded images but no extracted text (< ``min_text_chars``)
  are SKIPPED — almost always full-page decorative photos / banners.

This roughly halves the vision pass on long corporate reports without
adding new LLM or OCR calls (we reuse pdf_parser's already-extracted text).
"""

from __future__ import annotations

import warnings
from typing import Any


def _load_page_texts(pages_dir: str) -> dict[int, str]:
    """Load `{page_number: raw_text}` from `pdf_parser` output.

    Tries (in order):
      1. ``<pages_dir>/json/page_NNN.json`` files
      2. ``<pages_dir>/json/all_pages.json``
      3. ``<pages_dir>`` itself if it's a JSON file

    Falls back to ``{}`` on any failure — the caller treats that as
    "no text known" and reverts to the legacy unfiltered behaviour.
    """
    try:
        from tree_index.utils.loader import load_page_texts  # noqa: PLC0415
    except ImportError:
        return {}

    candidates = [
        f"{pages_dir.rstrip('/')}/json",
        f"{pages_dir.rstrip('/')}/json/all_pages.json",
        pages_dir,
    ]
    for path in candidates:
        try:
            texts = load_page_texts(path)
            if texts:
                return texts
        except Exception:
            continue
    return {}


def detect_visual_pages(
    pdf_path: str,
    min_drawings: int = 15,
    min_images:   int = 1,
    pages_dir:    str | None = None,
    min_text_chars: int = 50,
    max_text_chars_for_chart: int = 2500,
) -> list[int]:
    """Return 1-based page numbers likely to contain charts or images.

    Args:
        pdf_path:       Path to the PDF.
        min_drawings:   Minimum number of vector drawings for a page to qualify.
                        Running-header rules have ~2-3 drawings; real charts
                        have dozens. 15 rejects decorative lines while keeping
                        charts.
        min_images:     Minimum number of embedded raster images. Default 1 =
                        any embedded image counts.
        pages_dir:      Optional pdf_parser output directory (e.g. ``"output"``).
                        When provided, enables the textless-page filter that
                        skips embedded-image pages with < ``min_text_chars``
                        characters of extracted text. Vector-chart pages are
                        gated against ``max_text_chars_for_chart``.
        min_text_chars: Minimum extracted text per page to keep an
                        embedded-image-only page in the candidate set.
        max_text_chars_for_chart:
                        Maximum extracted text per page to keep a vector-rich
                        page as a chart candidate. Real chart / infographic /
                        map pages on annual-report layouts cluster at
                        100-2500 chars (KPI tiles, geo-pie chart with legend,
                        bar-chart with axis labels and callouts). Dense
                        P&L / Notes tables — whose cell borders also trip
                        ``min_drawings`` — cluster at 4000+ chars. 2500 is
                        the natural break-point between the two on the
                        Divi's annual-report sample; raise it (e.g. 3500)
                        for slide-deck PDFs whose chart pages carry more
                        body text. Only applied when ``pages_dir`` is
                        provided.

    Returns:
        Sorted list of 1-based page numbers.
    """
    try:
        import fitz  # noqa: PLC0415
    except ImportError:
        warnings.warn("[visual_density] PyMuPDF not installed — returning empty list.")
        return []

    try:
        doc = fitz.open(pdf_path)
    except Exception as exc:
        warnings.warn(f"[visual_density] cannot open {pdf_path}: {exc}")
        return []

    # Load page texts once (only if filtering requested) — silently empty on miss.
    page_texts: dict[int, str] = _load_page_texts(pages_dir) if pages_dir else {}
    filter_active = bool(page_texts)

    visual: list[int] = []
    try:
        for i, page in enumerate(doc):
            page_num = i + 1
            try:
                n_draw = len(page.get_drawings())
            except Exception:
                n_draw = 0
            try:
                n_img = len(page.get_images())
            except Exception:
                n_img = 0

            # Vector-chart pages: gate against max_text_chars_for_chart when
            # text is available. Without this gate, dense financial-table
            # pages (whose cell borders accumulate dozens of vector drawings)
            # are misread as chart pages and fed to the vision LLM.
            if n_draw >= min_drawings:
                if not filter_active:
                    visual.append(page_num)
                    continue
                page_text = page_texts.get(page_num, "")
                if len(page_text.strip()) < max_text_chars_for_chart:
                    visual.append(page_num)
                # else: text-dominant page with table borders → not a chart → skip
                continue

            # Embedded-image-only pages: apply the text filter when active.
            if n_img >= min_images:
                if not filter_active:
                    visual.append(page_num)
                    continue
                page_text = page_texts.get(page_num, "")
                if len(page_text.strip()) >= min_text_chars:
                    visual.append(page_num)
                # else: textless embedded image → decoration → skip
    finally:
        doc.close()

    return visual
