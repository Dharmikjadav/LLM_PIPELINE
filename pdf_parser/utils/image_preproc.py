"""
Image preprocessing pipeline for OCR.

OpenCV-based primitives applied to rendered PDF page bitmaps before they
reach an OCR engine. The intent is to lift OCR accuracy on scanned /
low-quality pages without slowing down clean digital pages — see
``assess_quality()`` and ``recommend_pipeline()`` for the routing logic.

All functions take and return numpy uint8 arrays (BGR for colour, single
channel for greyscale). Apply them in this canonical order:

    1. deskew         — rotate to correct any small skew
    2. denoise        — fast non-local-means / median for scan noise
    3. clahe          — local contrast enhancement (uneven scan illumination)
    4. sharpen        — unsharp mask, only for blurry inputs
    5. binarize       — adaptive threshold; produces black-on-white for OCR

Each step is optional and the pipeline is composable via ``apply_pipeline()``.

Required: opencv-python-headless. The ImportError message points to the
exact install command when missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

try:
    import cv2  # noqa: PLC0415
    import numpy as np
except ImportError as exc:
    raise ImportError(
        "OpenCV/numpy not installed. Run: "
        "pip install opencv-python-headless numpy"
    ) from exc


# ── Quality assessment ───────────────────────────────────────────────────────

@dataclass
class ImageQuality:
    """Structural quality signals for a rendered page bitmap."""

    blur_score: float       # variance of Laplacian — higher = sharper
    skew_angle: float       # estimated rotation in degrees, 0 = upright
    contrast: float         # std of greyscale intensity, 0..127.5
    is_blurry: bool         # blur_score below BLUR_THRESHOLD
    is_skewed: bool         # |skew_angle| > 0.5 deg
    is_low_contrast: bool   # contrast < CONTRAST_THRESHOLD
    is_low_quality: bool    # any of the three above

    def to_dict(self) -> dict:
        return {
            "blur_score":      round(self.blur_score, 2),
            "skew_angle":      round(self.skew_angle, 2),
            "contrast":        round(self.contrast, 2),
            "is_blurry":       self.is_blurry,
            "is_skewed":       self.is_skewed,
            "is_low_contrast": self.is_low_contrast,
            "is_low_quality":  self.is_low_quality,
        }


# Empirically chosen on a mix of clean digital and noisy scanned pages.
BLUR_THRESHOLD     = 100.0    # var-Laplacian under this → blurry
CONTRAST_THRESHOLD = 35.0     # greyscale std under this → washed out
SKEW_DETECT_DEG    = 0.5      # absolute angle to flag as skewed


def _to_grey(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def assess_quality(img: np.ndarray) -> ImageQuality:
    """Cheap (~5 ms) per-page quality probe. Drives the routing decision."""
    grey = _to_grey(img)
    blur_score = float(cv2.Laplacian(grey, cv2.CV_64F).var())
    contrast   = float(grey.std())
    skew_angle = _estimate_skew(grey)

    is_blurry       = blur_score < BLUR_THRESHOLD
    is_skewed       = abs(skew_angle) > SKEW_DETECT_DEG
    is_low_contrast = contrast < CONTRAST_THRESHOLD

    return ImageQuality(
        blur_score=blur_score,
        skew_angle=skew_angle,
        contrast=contrast,
        is_blurry=is_blurry,
        is_skewed=is_skewed,
        is_low_contrast=is_low_contrast,
        is_low_quality=is_blurry or is_skewed or is_low_contrast,
    )


def _estimate_skew(grey: np.ndarray) -> float:
    """Estimate skew via the bounding rect of dark-text pixels.

    Cheap and robust on text-dominant pages. Returns degrees; positive =
    counter-clockwise rotation needed to deskew.
    """
    # Invert so text is white on black, then threshold-find non-zero pixels.
    inv = cv2.bitwise_not(grey)
    _, bw = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(bw > 0))
    if coords.size == 0:
        return 0.0
    angle = cv2.minAreaRect(coords)[-1]
    # OpenCV returns angle in (-90, 0] for the rect's longer side. Normalise.
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    return float(angle)


# ── Primitives ───────────────────────────────────────────────────────────────

def deskew(img: np.ndarray, angle: float | None = None) -> np.ndarray:
    """Rotate ``img`` to correct skew. ``angle`` auto-estimated when None."""
    if angle is None:
        angle = _estimate_skew(_to_grey(img))
    if abs(angle) < 0.1:
        return img
    h, w = img.shape[:2]
    centre = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(centre, angle, 1.0)
    return cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def denoise(img: np.ndarray, strength: int = 7) -> np.ndarray:
    """Fast non-local-means denoising for scan noise. Greyscale-aware."""
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, None, h=strength,
                                         templateWindowSize=7,
                                         searchWindowSize=21)
    return cv2.fastNlMeansDenoisingColored(img, None, h=strength,
                                            hColor=strength,
                                            templateWindowSize=7,
                                            searchWindowSize=21)


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0,
                tile: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation.

    Operates on the L channel for colour, on the image directly for greyscale.
    Best at lifting faint photocopies / unevenly lit scans.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    if img.ndim == 2:
        return clahe.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def sharpen(img: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """Unsharp-mask sharpening. ``amount`` ~1.0 is mild, 2.0 aggressive."""
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=2.0)
    return cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)


def binarize_adaptive(img: np.ndarray, block_size: int = 31,
                      c: int = 10) -> np.ndarray:
    """Adaptive threshold → binary image. Returns a single-channel uint8."""
    grey = _to_grey(img)
    return cv2.adaptiveThreshold(
        grey, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size, c,
    )


# ── Pipeline ─────────────────────────────────────────────────────────────────

# Named pipelines keyed by routing decision in ocr_router.py.
PIPELINE_MINIMAL: tuple[str, ...] = ("deskew",)
PIPELINE_STANDARD: tuple[str, ...] = ("deskew", "clahe")
PIPELINE_AGGRESSIVE: tuple[str, ...] = (
    "deskew", "denoise", "clahe", "sharpen",
)
PIPELINE_BINARIZE: tuple[str, ...] = (
    "deskew", "denoise", "clahe", "binarize",
)

_STEPS = {
    "deskew":   deskew,
    "denoise":  denoise,
    "clahe":    apply_clahe,
    "sharpen":  sharpen,
    "binarize": binarize_adaptive,
}


def apply_pipeline(img: np.ndarray, steps: Sequence[str]) -> np.ndarray:
    """Run a named sequence of preprocessing steps on ``img``."""
    out = img
    for step in steps:
        fn = _STEPS.get(step)
        if fn is None:
            raise ValueError(f"unknown preprocessing step: {step!r}")
        out = fn(out)
    return out


def recommend_pipeline(quality: ImageQuality) -> tuple[str, ...]:
    """Pick a preprocessing pipeline from a quality assessment.

    - clean digital scan         → MINIMAL (just deskew if needed)
    - faint / uneven illum       → STANDARD (clahe)
    - blurry, low-contrast, etc. → AGGRESSIVE (full chain)
    """
    if quality.is_blurry or quality.is_low_contrast:
        return PIPELINE_AGGRESSIVE
    if quality.is_skewed:
        return PIPELINE_STANDARD
    return PIPELINE_MINIMAL
