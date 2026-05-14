"""
Batched OCR orchestrator.

Collects rendered + preprocessed page images and dispatches them to
``surya_ocr.run_surya_batch`` in chunks of ``OCR_BATCH_SIZE``. On a
GPU, Surya's batched forward pass processes 2-4× faster than per-page
calls because the autoregressive recognition transformer amortises
prompt-prep, attention, and PCIe transfer across the batch.

When Surya is not installed or returns nothing, each page falls back
to ``ocr_extractor.run_paddleocr`` individually — same shape, same
metadata fields, just a slower path.

Caller pattern (typical use from a batched parser refactor):

    batcher = BatchedOCR()
    for page_num, image, plan in iter_pages_to_ocr(pdf_path):
        batcher.add(page_num, image, plan)
    results = batcher.flush()           # dict[page_num, OCRResult.to_dict()]

Note: callers are responsible for rendering and preprocessing the
images before adding them; this module is engine + dispatch only.
"""

from __future__ import annotations

import warnings
from typing import Any

from pdf_parser import config

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


class BatchedOCR:
    """Per-document OCR batcher. Holds pending pages until flush()."""

    def __init__(self, batch_size: int | None = None) -> None:
        self.batch_size = int(
            batch_size if batch_size is not None
            else getattr(config, "OCR_BATCH_SIZE", 8)
        )
        self._pending: list[tuple[int, Any, Any]] = []  # (page, image, plan)

    def add(self, page_number: int, image: "np.ndarray", plan: Any) -> None:
        """Queue one page for batched OCR."""
        self._pending.append((page_number, image, plan))

    def flush(self) -> dict[int, dict[str, Any]]:
        """Run all queued pages through Surya batches; return per-page results.

        Pages whose ``plan.engine != "surya"`` are sent through PaddleOCR
        individually, since PaddleOCR doesn't expose a batched API.
        """
        from pdf_parser.extractors import surya_ocr  # noqa: PLC0415
        from pdf_parser.extractors.ocr_extractor import (  # noqa: PLC0415
            run_paddleocr,
        )
        from pdf_parser.extractors.ocr_router import OCRResult  # noqa: PLC0415

        out: dict[int, dict[str, Any]] = {}
        if not self._pending:
            return out

        surya_jobs: list[tuple[int, "np.ndarray", Any]] = []
        paddle_jobs: list[tuple[int, "np.ndarray", Any]] = []
        for page, image, plan in self._pending:
            if plan.engine == "surya" and surya_ocr.is_available():
                surya_jobs.append((page, image, plan))
            else:
                paddle_jobs.append((page, image, plan))

        # ── Surya: process in chunks of self.batch_size ──────────────────
        for start in range(0, len(surya_jobs), self.batch_size):
            chunk = surya_jobs[start : start + self.batch_size]
            images = [c[1] for c in chunk]
            try:
                batch_raw = surya_ocr.run_surya_batch(images)
            except Exception as exc:
                warnings.warn(f"[ocr_batcher] surya batch failed: {exc}; "
                              "falling back to per-page paddle")
                paddle_jobs.extend(chunk)
                continue

            for (page, _img, plan), raw in zip(chunk, batch_raw):
                if not raw.get("text"):
                    # Surya empty → individual PaddleOCR retry.
                    paddle_jobs.append((page, _img, plan))
                    continue
                out[page] = OCRResult(
                    text=raw["text"],
                    confidence=raw["confidence"],
                    ocr_engine=raw["ocr_engine"],
                    blocks=raw["blocks"],
                    quality={},  # caller fills with assess_quality if needed
                    dpi=plan.dpi,
                    pipeline=list(plan.preprocessing_steps),
                ).to_dict()

        # ── Paddle: per-page, no batching ────────────────────────────────
        for page, image, plan in paddle_jobs:
            raw = run_paddleocr(image)
            out[page] = OCRResult(
                text=raw.get("text", ""),
                confidence=raw.get("confidence", 0.0),
                ocr_engine=raw.get("ocr_engine", "paddleocr"),
                blocks=raw.get("blocks", []),
                quality={},
                dpi=plan.dpi,
                pipeline=list(plan.preprocessing_steps),
            ).to_dict()

        self._pending.clear()
        return out


def batched_ocr(
    pages: list[tuple[int, "np.ndarray", Any]],
    batch_size: int | None = None,
) -> dict[int, dict[str, Any]]:
    """Convenience: batch-OCR a precomputed list of (page, image, plan)."""
    b = BatchedOCR(batch_size=batch_size)
    for p, img, plan in pages:
        b.add(p, img, plan)
    return b.flush()
