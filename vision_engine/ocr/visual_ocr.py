"""
PaddleOCR applied to image files (not PDF pages).

Used to extract text from charts, tables embedded as images, infographics,
and scanned forms before sending them to the vision model. The OCR text is
passed as context in the LLM prompt to improve accuracy on small labels and
numbers.

Same lazy-singleton pattern as pdf_parser/extractors/ocr_extractor.py.
"""

from __future__ import annotations

import warnings
from typing import Any

from vision_engine import config

# Module-level singleton — created on first call.
_ocr_model: Any = None


def _build_paddle_ocr(PaddleOCR: Any) -> Any:
    """Construct PaddleOCR across 2.x / 3.0–3.4 / 3.5+, GPU-aware.

    The kwarg surface keeps shifting between minor versions — 3.5 removed
    both ``show_log`` and ``use_angle_cls`` and now raises ``ValueError``
    (not ``TypeError``) for unknown kwargs. We try the richest call first
    and progressively strip kwargs the running version rejects.

    Honour ``config.OCR_USE_GPU = False`` to force CPU even if GPU is available.
    """
    use_gpu = bool(getattr(config, "OCR_USE_GPU", False))

    # PaddleOCR 3.5 + paddlepaddle 3.3 has a OneDNN executor bug that hits
    # at predict time on certain models — disabling MKL-DNN at construction
    # time bypasses it. Older versions ignore the kwarg via TypeError and
    # we fall through to a signature without it.
    attempts: list[dict[str, Any]] = []
    if use_gpu:
        # PaddleOCR 3.5+ with GPU + onednn off (the safe modern path).
        attempts.append({
            "lang":          config.OCR_LANGUAGE,
            "device":        "gpu",
            "enable_mkldnn": False,
        })
        # PaddleOCR 3.0–3.4 with device + angle cls.
        attempts.append({
            "use_angle_cls": config.OCR_USE_ANGLE_CLS,
            "lang":          config.OCR_LANGUAGE,
            "device":        "gpu",
        })
        # PaddleOCR 2.x with explicit GPU.
        attempts.append({
            "use_angle_cls": config.OCR_USE_ANGLE_CLS,
            "lang":          config.OCR_LANGUAGE,
            "use_gpu":       True,
            "show_log":      False,
        })

    # CPU / auto-detect attempts — modern path first.
    attempts.append({"lang": config.OCR_LANGUAGE, "enable_mkldnn": False})
    attempts.append({"lang": config.OCR_LANGUAGE})
    attempts.append({
        "use_angle_cls": config.OCR_USE_ANGLE_CLS,
        "lang":          config.OCR_LANGUAGE,
        "show_log":      False,
    })
    attempts.append({
        "use_angle_cls": config.OCR_USE_ANGLE_CLS,
        "lang":          config.OCR_LANGUAGE,
    })
    attempts.append({})                              # last resort

    last_err: Exception | None = None
    for kwargs in attempts:
        try:
            return PaddleOCR(**kwargs)
        except (TypeError, ValueError) as exc:
            last_err = exc
            continue
    raise RuntimeError(
        f"Could not construct PaddleOCR with any known kwarg signature; "
        f"last error: {last_err!r}"
    )


def _get_ocr_model() -> Any:
    """Return the shared PaddleOCR instance, creating it on first access."""
    global _ocr_model
    if _ocr_model is None:
        try:
            from paddleocr import PaddleOCR  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "PaddleOCR is not installed. Run: pip install paddleocr paddlepaddle"
            ) from exc
        _ocr_model = _build_paddle_ocr(PaddleOCR)
    return _ocr_model


def _run_ocr(ocr: Any, image_path: str) -> Any:
    """Call the PaddleOCR instance across the 2.x / 3.x API split.

    PaddleOCR 3.5 dropped the ``cls`` kwarg and renamed ``ocr()`` to
    ``predict()`` (with ``ocr()`` kept as a thin alias that forwards to
    ``predict()`` and rejects ``cls``). 3.0–3.4 still accept ``ocr(cls=...)``.
    2.x requires ``cls=`` to enable the angle classifier. Try the most
    modern call first, then fall back.
    """
    if hasattr(ocr, "predict"):
        try:
            return ocr.predict(image_path)
        except (TypeError, ValueError):
            pass
    try:
        return ocr.ocr(image_path)
    except (TypeError, ValueError):
        return ocr.ocr(image_path, cls=config.OCR_USE_ANGLE_CLS)


def extract_text_from_image(image_path: str) -> str:
    """Run OCR on an image file and return all detected text as a single string.

    Args:
        image_path: Absolute path to a PNG/JPEG image file.

    Returns:
        Detected text joined by newlines. Returns "" on failure.
    """
    try:
        ocr = _get_ocr_model()
        result = _run_ocr(ocr, image_path)
    except Exception as exc:
        warnings.warn(f"[visual_ocr] OCR failed for {image_path}: {exc}")
        return ""

    return "\n".join(_extract_texts(result))


def extract_structured_text(image_path: str) -> list[dict[str, Any]]:
    """Run OCR and return structured blocks with text, confidence, and bbox.

    Args:
        image_path: Absolute path to the image file.

    Returns:
        List of dicts: [{text, confidence, bbox}].
        Empty list on failure or no text found.
    """
    try:
        ocr = _get_ocr_model()
        result = _run_ocr(ocr, image_path)
    except Exception as exc:
        warnings.warn(f"[visual_ocr] structured OCR failed for {image_path}: {exc}")
        return []

    return _extract_blocks(result)


def _extract_texts(result: Any) -> list[str]:
    """Pull plain text strings out of either result shape."""
    texts: list[str] = []
    for page in _iter_pages(result):
        if isinstance(page, dict):
            for t in page.get("rec_texts", []) or []:
                s = str(t).strip()
                if s:
                    texts.append(s)
        else:
            for line in page or []:
                try:
                    _, (text, _conf) = line
                except (ValueError, TypeError):
                    continue
                if text and str(text).strip():
                    texts.append(str(text).strip())
    return texts


def _extract_blocks(result: Any) -> list[dict[str, Any]]:
    """Pull (text, conf, bbox) triples out of either result shape."""
    blocks: list[dict[str, Any]] = []
    for page in _iter_pages(result):
        if isinstance(page, dict):
            texts  = page.get("rec_texts", []) or []
            scores = page.get("rec_scores", []) or []
            polys  = page.get("rec_polys", []) or page.get("rec_boxes", []) or []
            for i, t in enumerate(texts):
                s = str(t).strip()
                if not s:
                    continue
                conf = float(scores[i]) if i < len(scores) else 0.0
                bbox = polys[i] if i < len(polys) else None
                blocks.append({
                    "text":       s,
                    "confidence": round(conf, 4),
                    "bbox":       _to_jsonable(bbox),
                })
        else:
            for line in page or []:
                try:
                    bbox_pts, (text, confidence) = line
                except (ValueError, TypeError):
                    continue
                if text and str(text).strip():
                    blocks.append({
                        "text":       str(text).strip(),
                        "confidence": round(float(confidence), 4),
                        "bbox":       _to_jsonable(bbox_pts),
                    })
    return blocks


def _iter_pages(result: Any):
    """Yield the per-page entries regardless of whether result is the 2.x
    nested-list shape or the 3.5 list-of-dict shape."""
    if not result:
        return
    for entry in result:
        yield entry


def _to_jsonable(value: Any) -> Any:
    """Convert numpy arrays / nested arrays to plain Python lists for JSON."""
    if value is None:
        return None
    try:
        return value.tolist()  # numpy
    except AttributeError:
        return value
