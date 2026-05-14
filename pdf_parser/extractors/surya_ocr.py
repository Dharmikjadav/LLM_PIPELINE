"""
Surya OCR adapter — Phase 2 plumbing, optional install.

Surya is a transformer-based OCR family that outperforms PaddleOCR on
poor-quality scans and unusual scripts. It's heavier (~1.5 GB models +
~3 GB total disk with PyTorch) so it's installed via
``pdf_parser/requirements-advanced.txt``, not the default deps.

This module is import-safe even when surya isn't installed. Callers
should check ``is_available()`` before routing to ``run_surya()``.

The output schema mirrors the new structured shape from ocr_router so
upstream code doesn't have to know which engine produced the result.
"""

from __future__ import annotations

import warnings
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover — numpy is a renderer requirement
    np = None  # type: ignore[assignment]


_PREDICTORS_LOADED = False
_DET_PREDICTOR: Any = None
_REC_PREDICTOR: Any = None
_FND_PREDICTOR: Any = None
# Whether the loaded predictors use the >=0.10 API where Recognition takes a
# FoundationPredictor and is called with task_names= rather than langs=.
_USE_FOUNDATION_API: bool = False


def is_available() -> bool:
    """Return True if surya-ocr is importable. Does NOT load models."""
    try:
        import surya  # noqa: F401, PLC0415
        return True
    except ImportError:
        return False


def _load_predictors() -> tuple[Any, Any]:
    """Lazy-load surya predictors. ~6–10 s on first call (model load).

    Handles both API generations:
      0.6 – 0.9:  RecognitionPredictor() takes no args, called with langs=
      0.10+:       RecognitionPredictor(FoundationPredictor()), called with task_names=

    Returns (det_predictor, rec_predictor) — the foundation predictor (if
    used) is held on the module's _FND_PREDICTOR global so it stays alive
    for the life of the process.
    """
    global _PREDICTORS_LOADED, _DET_PREDICTOR, _REC_PREDICTOR
    global _FND_PREDICTOR, _USE_FOUNDATION_API
    if _PREDICTORS_LOADED:
        return _DET_PREDICTOR, _REC_PREDICTOR

    try:
        from surya.detection import DetectionPredictor  # noqa: PLC0415
        from surya.recognition import RecognitionPredictor  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "surya-ocr predictors not found. Run: "
            "pip install -r pdf_parser/requirements-advanced.txt"
        ) from exc

    _DET_PREDICTOR = DetectionPredictor()

    # New (>=0.10) API: RecognitionPredictor needs a FoundationPredictor.
    try:
        from surya.foundation import FoundationPredictor  # noqa: PLC0415
        _FND_PREDICTOR = FoundationPredictor()
        _REC_PREDICTOR = RecognitionPredictor(foundation_predictor=_FND_PREDICTOR)
        _USE_FOUNDATION_API = True
    except ImportError:
        # Old API: foundation module didn't exist yet.
        _REC_PREDICTOR = RecognitionPredictor()
        _USE_FOUNDATION_API = False
    except TypeError:
        # Foundation module present but constructor signature changed again —
        # fall back to no-arg construction (oldest path) so we still attempt
        # OCR rather than hard-failing the run.
        _REC_PREDICTOR = RecognitionPredictor()
        _USE_FOUNDATION_API = False

    _PREDICTORS_LOADED = True
    return _DET_PREDICTOR, _REC_PREDICTOR


def run_surya(
    image: "np.ndarray",
    languages: list[str] | None = None,
) -> dict[str, Any]:
    """Run Surya detection + recognition on a uint8 BGR array.

    Returns the structured shape from ``ocr_router.OCRResult.to_dict()``:
        {
          "text":       str,
          "confidence": float,                 # mean of per-line confidences
          "ocr_engine": "surya",
          "blocks":     [{ text, confidence, bbox }, ...],
        }

    On any internal failure, returns the empty shape with engine="surya"
    and confidence 0.0 — the router will then fall back to PaddleOCR.
    """
    languages = languages or ["en"]
    empty = {
        "text": "", "confidence": 0.0, "ocr_engine": "surya", "blocks": [],
    }
    if np is None:
        return empty

    try:
        det, rec = _load_predictors()
    except Exception as exc:
        warnings.warn(f"[surya_ocr] predictor load failed: {exc}")
        return empty

    try:
        from PIL import Image  # noqa: PLC0415
        # Surya wants PIL.Image RGB; we have BGR numpy.
        if image.ndim == 3:
            import cv2  # noqa: PLC0415
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
        else:
            pil = Image.fromarray(image).convert("RGB")

        if _USE_FOUNDATION_API:
            # >=0.10 API: task_names per image, no langs kwarg.
            results = rec(
                [pil], task_names=["ocr_with_boxes"],
                det_predictor=det,
            )
        else:
            # <=0.9 API: langs= per image.
            results = rec([pil], langs=[languages], det_predictor=det)
    except Exception as exc:
        warnings.warn(f"[surya_ocr] recognition failed: {exc}")
        return empty

    if not results:
        return empty

    return _format_surya_result(results[0])


def _format_surya_result(page_result: Any) -> dict[str, Any]:
    """Convert one Surya page result into the engine-agnostic schema."""
    blocks: list[dict[str, Any]] = []
    text_lines: list[str] = []
    confidences: list[float] = []

    for line in getattr(page_result, "text_lines", []) or []:
        text = (getattr(line, "text", "") or "").strip()
        if not text:
            continue
        conf = float(getattr(line, "confidence", 0.0) or 0.0)
        bbox = list(getattr(line, "bbox", []) or [])
        blocks.append({"text": text, "confidence": round(conf, 4), "bbox": bbox})
        text_lines.append(text)
        confidences.append(conf)

    mean_conf = (sum(confidences) / len(confidences)) if confidences else 0.0
    return {
        "text":       "\n".join(text_lines),
        "confidence": round(mean_conf, 4),
        "ocr_engine": "surya",
        "blocks":     blocks,
    }


def run_surya_batch(
    images: list["np.ndarray"],
    languages: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Run Surya on a batch of pages in a single GPU dispatch.

    Surya's transformer recognition model can process multiple page
    images in one forward pass, dropping per-page latency dramatically
    on a GPU. A typical RTX 5070 Ti class card processes ~2-4 pages/sec
    in batches of 8-16; per-page calls saturate at ~1 page/sec.

    Args:
        images:    List of uint8 BGR numpy arrays (one per page).
        languages: List of language codes — same set applies to every
                   image in the batch. Defaults to ``["en"]``.

    Returns:
        List of result dicts, one per input image, in the same order.
        On any failure, returns a list of empty results so the caller
        can fall back per-page to PaddleOCR without a crash.
    """
    languages = languages or ["en"]
    empty_one = {"text": "", "confidence": 0.0,
                 "ocr_engine": "surya", "blocks": []}
    if not images:
        return []
    if np is None:
        return [empty_one for _ in images]

    try:
        det, rec = _load_predictors()
    except Exception as exc:
        warnings.warn(f"[surya_ocr] predictor load failed: {exc}")
        return [empty_one for _ in images]

    try:
        from PIL import Image  # noqa: PLC0415
        import cv2  # noqa: PLC0415

        pil_images: list[Any] = []
        for arr in images:
            if arr.ndim == 3:
                rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                pil_images.append(Image.fromarray(rgb))
            else:
                pil_images.append(Image.fromarray(arr).convert("RGB"))

        if _USE_FOUNDATION_API:
            # >=0.10 API: one task_name per image.
            task_names = ["ocr_with_boxes"] * len(pil_images)
            results = rec(
                pil_images, task_names=task_names,
                det_predictor=det,
            )
        else:
            # <=0.9 API: one langs entry per image.
            langs_per_image = [languages] * len(pil_images)
            results = rec(pil_images, langs=langs_per_image, det_predictor=det)
    except Exception as exc:
        warnings.warn(f"[surya_ocr] batch recognition failed: {exc}")
        return [empty_one for _ in images]

    formatted: list[dict[str, Any]] = []
    for r in results or []:
        try:
            formatted.append(_format_surya_result(r))
        except Exception as exc:
            warnings.warn(f"[surya_ocr] result format failed: {exc}")
            formatted.append(dict(empty_one))

    # Pad with empties if the engine returned fewer results than inputs
    # (shouldn't happen, but defensive — the batched orchestrator pairs
    # results with inputs by index).
    while len(formatted) < len(images):
        formatted.append(dict(empty_one))
    return formatted
