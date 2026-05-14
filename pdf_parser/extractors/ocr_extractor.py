"""
PaddleOCR extractor for scanned / image-only PDF pages.

Two entry points:

- ``ocr_page(page)`` — legacy signature, kept for any caller that already
  passes a ``fitz.Page``. Renders at the legacy DPI and returns the old
  ``{"text", "blocks"}`` shape.

- ``run_paddleocr(image, ...)`` — new entry point used by the OCR router.
  Takes a preprocessed numpy uint8 array (from
  ``pdf_parser.utils.image_preproc``) and returns the engine-agnostic
  ``OCRResult`` dict shape.

Design notes:
- Lazy import of paddleocr — avoids the ~3s startup cost on digital PDFs.
- Singleton model — reused across pages to keep per-page latency low.
- PaddleOCR's API takes a file path, so we write a temp PNG. The new path
  also takes a file path so OpenCV/numpy callers don't have to round-trip.
"""

from __future__ import annotations

import io
import os
import tempfile
import warnings
from typing import Any

import fitz  # PyMuPDF

from pdf_parser import config

try:
    import numpy as np
except ImportError:  # pragma: no cover — opencv pulls numpy in too
    np = None  # type: ignore[assignment]


# Module-level singleton — populated on first call.
_ocr_model: Any = None


def _get_ocr_model() -> Any:
    """Return the shared PaddleOCR instance, creating it on first access."""
    global _ocr_model
    if _ocr_model is None:
        try:
            from paddleocr import PaddleOCR  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "PaddleOCR is not installed.  Run: pip install paddleocr paddlepaddle"
            ) from exc

        # PaddleOCR 3.x removed `show_log` AND changed the rejection
        # error from TypeError (2.x) to ValueError (3.x — "Unknown
        # argument: show_log"). Catch both so the fall-through to the
        # 3.x signature works regardless of installed version.
        try:
            _ocr_model = PaddleOCR(
                use_angle_cls=config.OCR_USE_ANGLE_CLS,
                lang=config.OCR_LANGUAGE,
                show_log=False,
            )
        except (TypeError, ValueError):
            _ocr_model = PaddleOCR(
                use_angle_cls=config.OCR_USE_ANGLE_CLS,
                lang=config.OCR_LANGUAGE,
            )
    return _ocr_model


def render_page_to_image(page: fitz.Page) -> bytes:
    """Rasterise a fitz page to PNG bytes at the legacy OCR_RENDER_DPI."""
    zoom = config.OCR_RENDER_DPI / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    return pix.tobytes("png")


# ── Legacy entry point ───────────────────────────────────────────────────────

def ocr_page(page: fitz.Page) -> dict[str, Any]:
    """Render and OCR a fitz page. Returns ``{text, blocks}`` (legacy shape)."""
    png_bytes = render_page_to_image(page)
    raw = _ocr_png_bytes(png_bytes)
    return {"text": raw["text"], "blocks": raw["blocks"]}


# ── New structured entry point ───────────────────────────────────────────────

def run_paddleocr(
    image: "np.ndarray | bytes | str",
) -> dict[str, Any]:
    """Run PaddleOCR on a numpy array, raw PNG bytes, or a file path.

    Returns:
        {
          "text":       str,
          "confidence": float,
          "ocr_engine": "paddleocr",
          "blocks":     [{ text, confidence, bbox }, ...],
        }

    The router fills in ``quality``, ``dpi`` and ``pipeline`` after the
    fact; this function only reports what the engine produced.
    """
    empty = {"text": "", "confidence": 0.0,
             "ocr_engine": "paddleocr", "blocks": []}

    if isinstance(image, str):
        return _ocr_path(image)

    if isinstance(image, bytes):
        return _ocr_png_bytes(image)

    if np is not None and isinstance(image, np.ndarray):
        return _ocr_numpy(image)

    warnings.warn(f"[ocr_extractor] unsupported input type {type(image)!r}")
    return empty


def _ocr_numpy(image: "np.ndarray") -> dict[str, Any]:
    """OCR a numpy array. Writes a temp PNG because PaddleOCR wants a path."""
    try:
        import cv2  # noqa: PLC0415
    except ImportError:
        warnings.warn(
            "[ocr_extractor] OpenCV not installed — install opencv-python-headless"
        )
        return {"text": "", "confidence": 0.0,
                "ocr_engine": "paddleocr", "blocks": []}

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        cv2.imwrite(tmp_path, image)
        return _ocr_path(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _ocr_png_bytes(png_bytes: bytes) -> dict[str, Any]:
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(png_bytes)
            tmp_path = tmp.name
        return _ocr_path(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _ocr_path(image_path: str) -> dict[str, Any]:
    ocr_model = _get_ocr_model()
    result = ocr_model.ocr(image_path, cls=config.OCR_USE_ANGLE_CLS)

    blocks: list[dict[str, Any]] = []
    text_lines: list[str] = []
    confidences: list[float] = []

    if result and result[0]:
        for line in result[0]:
            if not line:
                continue
            try:
                bbox_pts, (text, conf) = line
            except (ValueError, TypeError):
                continue
            text = (text or "").strip()
            if not text:
                continue
            confidences.append(float(conf))
            blocks.append({
                "text":       text,
                "confidence": round(float(conf), 4),
                "bbox":       bbox_pts,
            })
            text_lines.append(text)

    mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return {
        "text":       "\n".join(text_lines),
        "confidence": round(mean_conf, 4),
        "ocr_engine": "paddleocr",
        "blocks":     blocks,
    }
