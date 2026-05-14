"""
OCR router — picks the right engine + DPI + preprocessing per page.

Decision inputs
───────────────
- ``PageClassification`` from ``pdf_parser.page_classifier``
  (already labels pages text|scanned|table|chart|mixed)
- An ``ImageQuality`` from ``image_preproc.assess_quality``
  (blur / skew / contrast signals, ~5 ms per page)
- Config flags (engine preference, advanced-mode opt-in)

Decision outputs
────────────────
``OCRPlan(engine, dpi, preprocessing_steps, languages)``

Routing rules
─────────────
- ``text`` page or non-OCR page    → no OCR (caller skips)
- ``OCR_ENGINE = "surya"``:
    every OCR-needed page is routed to Surya (when installed).
    DPI / preproc still varies by quality so output stays correct:
      scanned-poor → Surya @ 500 DPI, AGGRESSIVE preproc
      scanned-clean / mixed / table → Surya @ 300 DPI, STANDARD/MINIMAL
    When Surya isn't importable, the router falls back to PaddleOCR
    with the same DPI / preproc choice (transparent degradation).
- ``OCR_ENGINE = "auto"``:
    Surya only for scanned + low-quality. Other pages → PaddleOCR.
- ``OCR_ENGINE = "paddleocr"``:
    PaddleOCR everywhere, ignore Surya even if installed.

OCR result shape (engine-agnostic)
──────────────────────────────────
``OCRResult.to_dict()`` is the canonical shape every engine returns:

    {
      "text":       str,
      "confidence": float,                # mean over blocks
      "ocr_engine": "paddleocr" | "surya",
      "blocks": [
          {"text": str, "confidence": float, "bbox": [...]}
      ],
      "quality":    ImageQuality.to_dict(),
      "dpi":        int,
      "pipeline":   ["deskew", "clahe", ...],
    }
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from pdf_parser import config
from pdf_parser.utils.image_preproc import (
    PIPELINE_AGGRESSIVE,
    PIPELINE_MINIMAL,
    PIPELINE_STANDARD,
    ImageQuality,
)


@dataclass
class OCRPlan:
    """The routing decision for one page."""

    engine:               str               # "paddleocr" | "surya" | "skip"
    dpi:                  int
    preprocessing_steps:  Sequence[str]
    languages:            tuple[str, ...] = ("en",)
    reason:               str = ""

    def to_dict(self) -> dict:
        return {
            "engine":              self.engine,
            "dpi":                 self.dpi,
            "preprocessing_steps": list(self.preprocessing_steps),
            "languages":           list(self.languages),
            "reason":              self.reason,
        }


@dataclass
class OCRResult:
    """Engine-agnostic OCR result for one page."""

    text:       str = ""
    confidence: float = 0.0
    ocr_engine: str = ""
    blocks:     list[dict[str, Any]] = field(default_factory=list)
    quality:    dict[str, Any] = field(default_factory=dict)
    dpi:        int = 0
    pipeline:   list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "text":       self.text,
            "confidence": round(self.confidence, 4),
            "ocr_engine": self.ocr_engine,
            "blocks":     self.blocks,
            "quality":    self.quality,
            "dpi":        self.dpi,
            "pipeline":   self.pipeline,
        }


def _surya_available() -> bool:
    """Cached probe — surya_ocr.is_available() itself is a try/except import,
    which is fast (sys.modules hit on the 2nd call) but we still avoid the
    repeated function-call overhead across hundreds of pages."""
    if not hasattr(_surya_available, "_cached"):
        try:
            from pdf_parser.extractors import surya_ocr  # noqa: PLC0415
            _surya_available._cached = surya_ocr.is_available()  # type: ignore[attr-defined]
        except Exception:
            _surya_available._cached = False  # type: ignore[attr-defined]
    return _surya_available._cached  # type: ignore[attr-defined]


def plan_for_classification(
    page_class: Any,
    quality: ImageQuality | None = None,
) -> OCRPlan:
    """Pick engine + DPI + preproc based on classifier + quality signals.

    ``page_class`` is duck-typed: anything with ``type`` and ``needs_ocr``
    attributes works. We accept ``None`` for ``quality`` to support the
    decision-only path that fires before any rendering happens — in that
    case the conservative "scanned-poor" plan is used for scanned pages.
    """
    ptype = getattr(page_class, "type", "mixed")
    needs_ocr = getattr(page_class, "needs_ocr", False)

    # ── Pages that don't need OCR at all ─────────────────────────────────
    if not needs_ocr or ptype == "text":
        return OCRPlan(
            engine="skip", dpi=0,
            preprocessing_steps=(),
            reason="page has digital text / no OCR needed",
        )

    # Whether the active config + installation lets us route to Surya.
    surya_forced = config.OCR_ENGINE == "surya"
    surya_auto   = config.OCR_ENGINE == "auto"
    surya_can_run = (surya_forced or surya_auto) and _surya_available()

    # ── Scanned: route by quality (or worst-case if unknown) ─────────────
    if ptype == "scanned":
        # Decide quality bucket. Without a sample, assume poor — we'd rather
        # spend extra DPI than lose accuracy on the first page.
        is_poor = quality is None or quality.is_low_quality

        if is_poor:
            if surya_can_run:
                return OCRPlan(
                    engine="surya",
                    dpi=config.OCR_RENDER_DPI_HIGH_QUALITY,
                    preprocessing_steps=PIPELINE_AGGRESSIVE,
                    reason="scanned + low quality → surya hi-DPI aggressive",
                )
            return OCRPlan(
                engine="paddleocr",
                dpi=config.OCR_RENDER_DPI_HIGH_QUALITY,
                preprocessing_steps=PIPELINE_AGGRESSIVE,
                reason="scanned + low quality → paddle hi-DPI aggressive",
            )

        # Clean scan. Force-Surya mode keeps Surya here; "auto" falls to paddle.
        if surya_forced and surya_can_run:
            return OCRPlan(
                engine="surya",
                dpi=config.OCR_RENDER_DPI,
                preprocessing_steps=PIPELINE_MINIMAL,
                reason="scanned + clean → surya default-DPI minimal",
            )
        return OCRPlan(
            engine="paddleocr",
            dpi=config.OCR_RENDER_DPI,
            preprocessing_steps=PIPELINE_MINIMAL,
            reason="scanned + clean → paddle default-DPI minimal",
        )

    # ── Mixed / table-with-image / chart-page: standard pipeline ─────────
    if surya_forced and surya_can_run:
        return OCRPlan(
            engine="surya",
            dpi=config.OCR_RENDER_DPI,
            preprocessing_steps=PIPELINE_STANDARD,
            reason=f"{ptype} → surya default-DPI standard",
        )
    return OCRPlan(
        engine="paddleocr",
        dpi=config.OCR_RENDER_DPI,
        preprocessing_steps=PIPELINE_STANDARD,
        reason=f"{ptype} → paddle default-DPI standard",
    )


def plan_to_pipeline_name(plan: OCRPlan) -> str:
    """Pretty name for the chosen preproc pipeline (used in logs/output)."""
    steps = tuple(plan.preprocessing_steps)
    if steps == PIPELINE_MINIMAL:
        return "minimal"
    if steps == PIPELINE_STANDARD:
        return "standard"
    if steps == PIPELINE_AGGRESSIVE:
        return "aggressive"
    return ",".join(steps) if steps else "none"


def plan_for_image_region(image_meta: dict[str, Any] | None = None) -> OCRPlan:
    """Plan for OCRing a single embedded image region on a ``mixed`` page.

    Used to pull fine-grained label text out of charts / diagrams /
    infographics WITHOUT re-OCRing the surrounding text — that's already
    extracted digitally. Image regions tend to be sharper than full-page
    scans (they're pre-rendered by the document author), so we use a
    lighter pipeline at the standard DPI.
    """
    if config.OCR_ENGINE == "surya" and _surya_available():
        return OCRPlan(
            engine="surya",
            dpi=config.OCR_RENDER_DPI,
            preprocessing_steps=PIPELINE_STANDARD,
            reason="mixed page → per-region OCR on embedded image (surya)",
        )
    return OCRPlan(
        engine="paddleocr",
        dpi=config.OCR_RENDER_DPI,
        preprocessing_steps=PIPELINE_STANDARD,
        reason="mixed page → per-region OCR on embedded image",
    )
