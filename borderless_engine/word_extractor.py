"""
Word-level bbox extraction for the borderless-table engine.

Returns a list of ``Word`` records, one per visible word, with axis-aligned
bbox coordinates. Two paths:

  - ``extract_words_native``  → pdfplumber word boxes for digital PDFs.
                                Per-word resolution, native font metrics,
                                confidence 1.0.

  - ``extract_words_ocr``     → PaddleOCR line boxes split into pseudo-words
                                by char-width estimation. PaddleOCR's
                                ``ocr()`` returns LINE polygons, not word
                                polygons, so we slice each line at every
                                whitespace boundary, distributing the
                                line's x-range proportionally to the
                                character counts on either side. Imperfect
                                but it gives the clustering algorithm
                                enough resolution to find column edges.

Coordinate system
─────────────────
Both paths emit PDF-point coordinates with the page-top-left origin, so
the clustering / reconstruction stages can blindly compare values
without caring which path produced them. The OCR path internally
converts from pixel-space (at the render DPI) to PDF points before
returning.
"""

from __future__ import annotations

import os
import tempfile
import warnings
from dataclasses import dataclass
from typing import Any

from borderless_engine import config


@dataclass
class Word:
    """One axis-aligned word with bbox in PDF points."""

    text:       str
    bbox:       list[float]              # [x0, y0, x1, y1]
    confidence: float = 1.0              # 1.0 for native, OCR conf otherwise
    source:     str = "native"           # "native" | "ocr"


# ── Native path (pdfplumber) ─────────────────────────────────────────────────

def extract_words_native(
    pdf_path: str,
    page_number: int,
    region_bbox: list[float] | None = None,
) -> list[Word]:
    """Pull pdfplumber word records from the page, clipped to ``region_bbox``.

    Returns an empty list when pdfplumber is not installed, the page is
    out of range, or no words intersect the region. Per-word confidence
    is 1.0 — native text is exact.
    """
    try:
        import pdfplumber  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "pdfplumber is required for native word extraction.\n"
            "Install:  pip install pdfplumber"
        ) from exc

    try:
        pdf = pdfplumber.open(pdf_path)
    except Exception as exc:
        warnings.warn(f"[borderless_engine] cannot open {pdf_path}: {exc}")
        return []

    out: list[Word] = []
    try:
        idx = page_number - 1
        if not (0 <= idx < len(pdf.pages)):
            return []
        page = pdf.pages[idx]
        if region_bbox and any(region_bbox):
            page = page.within_bbox(tuple(region_bbox))
        try:
            words = page.extract_words(
                extra_attrs=["size"], keep_blank_chars=False,
                use_text_flow=False,
            ) or []
        except Exception as exc:
            warnings.warn(
                f"[borderless_engine] extract_words failed on page "
                f"{page_number}: {exc}"
            )
            return []
        for w in words:
            text = (w.get("text") or "").strip()
            if not text:
                continue
            out.append(Word(
                text       = text,
                bbox       = [float(w["x0"]),  float(w["top"]),
                              float(w["x1"]), float(w["bottom"])],
                confidence = 1.0,
                source     = "native",
            ))
    finally:
        pdf.close()
    return out


# ── OCR path (PaddleOCR — line bboxes split into pseudo-words) ───────────────

_paddle_singleton: Any = None


def _get_paddle() -> Any:
    """Lazy-load the PaddleOCR singleton."""
    global _paddle_singleton
    if _paddle_singleton is not None:
        return _paddle_singleton
    try:
        from paddleocr import PaddleOCR  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "PaddleOCR is required for OCR-path word extraction.\n"
            "Install:  pip install paddleocr paddlepaddle"
        ) from exc
    # PaddleOCR 2.x raised TypeError on unknown args; 3.x raises
    # ValueError ("Unknown argument: show_log"). Catch both so the
    # version-fallback works either way.
    try:
        _paddle_singleton = PaddleOCR(
            use_angle_cls=True, lang=config.OCR_LANGUAGE, show_log=False,
        )
    except (TypeError, ValueError):
        _paddle_singleton = PaddleOCR(
            use_angle_cls=True, lang=config.OCR_LANGUAGE,
        )
    return _paddle_singleton


def extract_words_ocr(
    pdf_path: str,
    page_number: int,
    region_bbox: list[float] | None = None,
    dpi: int = config.OCR_RENDER_DPI,
) -> list[Word]:
    """Render the page (or region) to PNG, run PaddleOCR, split lines into words.

    Each PaddleOCR line gets sliced at whitespace boundaries. The line's
    pixel-x-range is distributed proportionally to character counts —
    not exact (PaddleOCR doesn't give us per-glyph positions) but
    accurate enough for column-edge voting at 300 DPI.

    The returned Word bboxes are in PDF-point coordinates so the
    clustering stage can compare them directly with native words.
    """
    import fitz  # noqa: PLC0415

    doc = fitz.open(pdf_path)
    try:
        idx = page_number - 1
        if not (0 <= idx < len(doc)):
            return []
        page    = doc[idx]
        page_w  = float(page.rect.width)
        page_h  = float(page.rect.height)
        clip    = fitz.Rect(*region_bbox) if region_bbox else page.rect
        zoom    = dpi / 72.0
        mat     = fitz.Matrix(zoom, zoom)
        pix     = page.get_pixmap(matrix=mat, clip=clip, alpha=False)
        fd, tmp = tempfile.mkstemp(
            prefix=f"bl_p{page_number:03d}_", suffix=".png",
        )
        os.close(fd)
        pix.save(tmp)
        px_w     = float(pix.width)
        px_h     = float(pix.height)
        clip_x0  = float(clip.x0)
        clip_y0  = float(clip.y0)
    finally:
        doc.close()

    try:
        result = _get_paddle().ocr(tmp, cls=True)
    except Exception as exc:
        warnings.warn(f"[borderless_engine] paddle.ocr failed: {exc}")
        result = None
    finally:
        try:
            os.unlink(tmp)
        except Exception:
            pass

    if not result or not result[0]:
        return []

    # Pixel → PDF-point scale. The render clip maps clip → (0, 0, px_w, px_h),
    # so an OCR pixel (x, y) is at PDF point (clip_x0 + x / zoom,
    # clip_y0 + y / zoom).
    out: list[Word] = []
    for line in result[0]:
        if not line or len(line) < 2:
            continue
        bbox_pts, (text, conf) = line[0], line[1]
        text = (text or "").strip()
        if not text:
            continue
        # Axis-aligned bbox over the 4-point polygon.
        xs = [float(p[0]) for p in bbox_pts]
        ys = [float(p[1]) for p in bbox_pts]
        line_x0, line_x1 = min(xs), max(xs)
        line_y0, line_y1 = min(ys), max(ys)

        # Slice the line at whitespace boundaries. We allocate each
        # piece a share of the line's x-range proportional to its
        # character count (with a fixed +1 for the trailing space, so
        # 'foo bar' splits at line_x0 + len('foo ') / total_chars * width).
        pieces = text.split()
        if not pieces:
            continue
        total_chars = sum(len(p) for p in pieces) + max(0, len(pieces) - 1)
        if total_chars <= 0:
            continue
        cursor_chars = 0
        line_w = line_x1 - line_x0
        for i, piece in enumerate(pieces):
            piece_chars = len(piece)
            x0_px = line_x0 + (cursor_chars / total_chars) * line_w
            cursor_chars += piece_chars
            x1_px = line_x0 + (cursor_chars / total_chars) * line_w
            cursor_chars += 1  # space between words
            # Pixel → PDF-point.
            bbox_pdf = [
                clip_x0 + x0_px / zoom,
                clip_y0 + line_y0 / zoom,
                clip_x0 + x1_px / zoom,
                clip_y0 + line_y1 / zoom,
            ]
            # Defensive clip to page bounds.
            bbox_pdf[0] = max(0.0, min(bbox_pdf[0], page_w))
            bbox_pdf[1] = max(0.0, min(bbox_pdf[1], page_h))
            bbox_pdf[2] = max(0.0, min(bbox_pdf[2], page_w))
            bbox_pdf[3] = max(0.0, min(bbox_pdf[3], page_h))
            out.append(Word(
                text       = piece,
                bbox       = bbox_pdf,
                confidence = float(conf),
                source     = "ocr",
            ))
    return out


# ── Hybrid: native first, OCR fallback ───────────────────────────────────────

def extract_words(
    pdf_path: str,
    page_number: int,
    region_bbox: list[float] | None = None,
    prefer_ocr: bool = False,
) -> list[Word]:
    """Native extraction first; fall back to OCR if it returns nothing.

    ``prefer_ocr=True`` skips the native path — useful when the caller
    has classified the page as scanned and knows native text would be
    empty.
    """
    if prefer_ocr:
        try:
            return extract_words_ocr(pdf_path, page_number, region_bbox)
        except ImportError as exc:
            warnings.warn(f"[borderless_engine] OCR unavailable: {exc}")
            return []
    words = extract_words_native(pdf_path, page_number, region_bbox)
    if words:
        return words
    try:
        return extract_words_ocr(pdf_path, page_number, region_bbox)
    except ImportError:
        return words


__all__ = [
    "Word",
    "extract_words",
    "extract_words_native",
    "extract_words_ocr",
]
