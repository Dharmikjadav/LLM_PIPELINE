"""Content-aware "text image" filter.

Decides whether an extracted image is worth keeping on disk. The intent is to
drop decorative content (logos, photos, signatures, banners) and keep only
images that carry readable information for downstream QA: charts with labels,
tables rendered as images, infographics, diagrams with text, screenshots.

Cheap structural checks run first; OCR is only invoked for ambiguous
candidates. PaddleOCR import failures fall through to a "keep" decision so a
broken environment never silently empties the output directory.
"""

from __future__ import annotations

import warnings

from pdf_parser import config

_ocr_unavailable_warned = False


def is_text_image(
    image_path: str,
    width: int,
    height: int,
) -> tuple[bool, str]:
    """Return ``(keep, reason)`` for a single saved image.

    ``reason`` is a short human-readable label so callers can log why an
    image was dropped: ``"logo-sized"``, ``"signature-shape"``,
    ``"too-small-for-text"``, ``"ocr<{N}"``, ``"ok:{N}chars"``,
    ``"ocr-error-keep"``, ``"ocr-unavailable-keep"``.
    """
    if width <= 0 or height <= 0:
        return False, "zero-dim"

    # 1. Logo-sized: both dimensions small.
    if (width  <= config.IMAGE_LOGO_MAX_DIM
            and height <= config.IMAGE_LOGO_MAX_DIM):
        return False, "logo-sized"

    # 2. Signature line: extreme aspect ratio with a thin short side.
    short_side = min(width, height)
    long_side  = max(width, height)
    aspect = long_side / max(1, short_side)
    if (aspect      >= config.IMAGE_SIGNATURE_MIN_ASPECT
            and short_side <  config.IMAGE_SIGNATURE_MAX_SHORT_SIDE):
        return False, "signature-shape"

    # 3. Tiny area — OCR isn't reliable below this and there's nowhere for
    #    enough text to live anyway.
    if width * height < config.IMAGE_MIN_TEXT_AREA_PX:
        return False, "too-small-for-text"

    # 4. OCR pass — only when explicitly enabled. PaddleOCR on every image
    #    was the single largest cost in pdf_parser (500 calls × 1-3s on a
    #    typical 100-page report). With OCR off we keep the structural
    #    filtering above and let any image that survives the cheap checks
    #    live; vision_engine renders whole pages downstream and gives the
    #    LLM far better visual context than a per-image OCR string would.
    if not getattr(config, "IMAGE_FILTER_USE_OCR", False):
        return True, "structural-ok"

    text = _safe_ocr(image_path)
    if text is None:
        return True, "ocr-unavailable-keep"

    alnum = sum(1 for ch in text if ch.isalnum())
    threshold = config.MIN_TEXT_CHARS_PER_IMAGE
    if alnum >= threshold:
        return True, f"ok:{alnum}chars"
    return False, f"ocr<{threshold}"


def _safe_ocr(image_path: str) -> str | None:
    """Run OCR via vision_engine's PaddleOCR singleton; return None on import error."""
    global _ocr_unavailable_warned
    try:
        from vision_engine.ocr.visual_ocr import extract_text_from_image  # noqa: PLC0415
    except ImportError:
        if not _ocr_unavailable_warned:
            warnings.warn(
                "[image_filter] vision_engine.ocr.visual_ocr unavailable — "
                "keeping every image. Install PaddleOCR or pass "
                "--keep-all-images to silence this."
            )
            _ocr_unavailable_warned = True
        return None
    try:
        return extract_text_from_image(image_path) or ""
    except Exception as exc:
        warnings.warn(f"[image_filter] OCR failed for {image_path}: {exc}")
        return ""
