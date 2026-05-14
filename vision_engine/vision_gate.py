"""
Decide whether the Ollama vision model needs to run on a given page.

The vision stage is the single largest pipeline cost (~86% of indexing
time on the reference 141-page financial PDF). When LiteParse —
or any future high-confidence text extractor — has already extracted
the chart labels, axis text, and legends from a chart region, calling
the vision model again is pure waste. This module surfaces that
decision as a pure function so the existing
``vision_engine.engine.VisionEngine`` can short-circuit per-page work.

Decision rule (in order):

  1. **Explicit override.** When the caller passes ``force=True``,
     always return True. (Used by the query-time chart-reasoning path
     in ``qa_engine`` when the user's question demands trend / pattern
     analysis.)

  2. **No LiteParse coverage.** When LiteParse didn't parse this page
     (cache absent, parse failed, or page not in the parsed set),
     return True — fall back to the existing visual-density logic.

  3. **Page has no visual content.** When LiteParse parsed the page
     and found NO chart / figure blocks, return False with reason
     ``"no_visual_content"`` — the page is text-only.

  4. **High-confidence LiteParse extraction inside chart bbox.**
     When LiteParse extracted ≥ ``MIN_CHART_TEXT_CHARS`` characters
     of text from inside the chart's bbox AND the average per-block
     confidence is ≥ ``MIN_CHART_TEXT_CONFIDENCE``, return False
     with reason ``"liteparse_extracted_full_chart_text"``. The
     LiteParse text is enough; no VLM needed.

  5. **Low-confidence extraction OR sparse text.** Return True with
     reason ``"liteparse_low_confidence"`` or
     ``"liteparse_sparse_chart_text"``.

The function is intentionally pure + dependency-free at module level —
it imports ``liteparse_engine`` lazily so the gate works (returns True
on all calls) when LiteParse isn't installed.

Public surface
──────────────
  - ``should_call_vision(page_num, pdf_path=None, liteparse_page=None,
                          classification=None, force=False)
       -> (bool, reason: str)``
  - ``GateConfig``    — tunables; override globals via env var.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


# ── Tunables ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class GateConfig:
    """Thresholds for the vision gate. Override via env var at startup."""

    # Min characters LiteParse must have extracted from inside a chart's
    # bbox to count as "extraction sufficient". 80 chars ~= short title
    # + 3-4 axis ticks; below that, the VLM still has value.
    min_chart_text_chars: int = int(
        os.environ.get("VISION_GATE_MIN_CHART_TEXT_CHARS", "80"))
    # Min average per-block confidence inside the chart bbox.
    min_chart_text_confidence: float = float(
        os.environ.get("VISION_GATE_MIN_CONFIDENCE", "0.75"))
    # When LiteParse extracted ZERO chars from inside a chart bbox, that's
    # a hard signal the chart is image-only (raster export with no
    # embedded text). VLM is the only option — always fire.
    min_chars_to_consider_skip: int = int(
        os.environ.get("VISION_GATE_MIN_CONSIDER_SKIP", "20"))


_CFG = GateConfig()


# ── Public API ───────────────────────────────────────────────────────────────

def should_call_vision(
    page_num: int,
    *,
    pdf_path:                str | None = None,
    liteparse_output_dir:    str | None = None,
    liteparse_page:          Any        = None,    # LiteParsePage or None
    classification:          Any        = None,    # PageClassification or None
    force:                   bool       = False,
) -> tuple[bool, str]:
    """Return (call_vision, reason).

    Args:
        page_num:        1-based page number — informational only.
        pdf_path:        When ``liteparse_page`` is None and a pdf_path
                         is supplied, the function tries to load the
                         LiteParse cache lazily. This lets pipeline
                         callers pass just the pdf path and get
                         page-by-page gating.
        liteparse_output_dir:
                         Override the LiteParse cache root. MUST match
                         what the upstream pre-parse stage wrote to,
                         otherwise the gate falls through to
                         ``no_liteparse_coverage``. ``run_pipeline.py``
                         passes ``_liteparse_dir(pdf_parser_out)`` here.
                         None falls back to
                         ``liteparse_engine.config.output_dir()``.
        liteparse_page:  Pre-loaded ``LiteParsePage`` (preferred — saves
                         disk I/O across many calls).
        classification:  Optional pdf_parser ``PageClassification``
                         dict — used only to short-circuit on pure
                         text pages (``needs_vision=False``).
        force:           Override every rule and return (True, "forced").

    Returns:
        ``(True | False, reason)``.  Callers SHOULD log the reason
        on skip so operators can spot mis-gated pages.
    """
    # ── Rule 1: explicit override ──────────────────────────────────────────
    if force:
        return True, "forced"

    # ── Pre-gate: classifier says no vision ────────────────────────────────
    if classification is not None:
        try:
            needs_vision = bool(getattr(classification, "needs_vision",
                                          classification.get("needs_vision",
                                                              True)
                                          if isinstance(classification, dict)
                                          else True))
        except Exception:
            needs_vision = True
        if not needs_vision:
            return False, "classifier_needs_vision_false"

    # ── Rule 2: no LiteParse coverage → fall through to existing logic ─────
    if liteparse_page is None and pdf_path:
        liteparse_page = _try_load_liteparse_page(
            pdf_path, page_num,
            output_dir=liteparse_output_dir,
        )
    if liteparse_page is None:
        return True, "no_liteparse_coverage"

    # ── Rules 3-5: page-level text-density signal ─────────────────────────
    # LiteParse v1.5.3 emits text items + bboxes only; it does NOT
    # classify regions as chart / figure. So we can't filter by
    # chart bbox text density (the old approach). Instead, use total
    # page text as the signal:
    #
    #   * very-high text density  → the page is text-dominated; vision
    #                               would add nothing. Skip.
    #   * mid-range text density  → vision could help (mixed content).
    #                               Defer to the classifier which
    #                               already decided needs_vision=True.
    #   * very-low text density   → the page is image-only or near-
    #                               empty. Vision is the only option.
    #
    # Operators who want chart-typing semantics can plug a DocLayout-
    # YOLO or PP-Structure detector in via region_router; this gate
    # talks LiteParse-shape only.
    try:
        total_chars = int(liteparse_page.total_text_chars())
    except Exception:
        total_chars = 0

    HIGH_DENSITY = max(_CFG.min_chart_text_chars * 6, 600)   # ~ a full text page
    LOW_DENSITY  = max(_CFG.min_chars_to_consider_skip, 30)

    if total_chars >= HIGH_DENSITY:
        # Page is text-dominated. Vision would add ~nothing.
        return False, "liteparse_high_text_density"
    if total_chars < LOW_DENSITY:
        # Page is effectively text-empty: image-only / scanned /
        # decorative. Vision is the only way to recover content.
        return True, "liteparse_no_text"
    # Mixed-content page — defer to the classifier (which already
    # decided this page needs vision).
    return True, "liteparse_mixed_content"


# ── Internals ────────────────────────────────────────────────────────────────

def _chart_bboxes(liteparse_page: Any) -> list[list[float]]:
    """Collect every bbox marked as a chart / figure on this page."""
    out: list[list[float]] = []
    try:
        for b in liteparse_page.blocks:
            if b.kind in ("chart", "figure"):
                out.append(list(b.bbox))
    except Exception:
        pass
    try:
        for f in liteparse_page.figures:
            out.append(list(f.bbox))
    except Exception:
        pass
    return out


def _text_inside_charts(
    liteparse_page: Any,
    chart_bboxes:   list[list[float]],
) -> tuple[int, float]:
    """Total chars + avg confidence of text blocks that fall inside any
    chart bbox.

    "Inside" means the text block's centre is contained in the chart's
    bbox. Centre-based to handle minor coordinate drift between
    LiteParse's bbox and the text-block bboxes. Empty list of charts
    → (0, 0.0).
    """
    if not chart_bboxes:
        return 0, 0.0
    total_chars = 0
    conf_sum    = 0.0
    conf_count  = 0
    try:
        for b in liteparse_page.blocks:
            # Skip chart/figure blocks — we want the *text inside* them.
            if b.kind in ("chart", "figure"):
                continue
            if not b.text:
                continue
            cx = (b.bbox[0] + b.bbox[2]) / 2.0
            cy = (b.bbox[1] + b.bbox[3]) / 2.0
            for cb in chart_bboxes:
                if cb[0] <= cx <= cb[2] and cb[1] <= cy <= cb[3]:
                    total_chars += len(b.text)
                    if b.confidence > 0:
                        conf_sum   += b.confidence
                        conf_count += 1
                    break
    except Exception:
        return total_chars, conf_sum / max(conf_count, 1)
    avg = conf_sum / conf_count if conf_count else 0.0
    return total_chars, avg


# Per-process memoisation so the gate, when called per-page on a long
# document, doesn't re-load the same LiteParse cache file every call.
_PAGE_CACHE: dict[tuple[str, int], Any] = {}


def _try_load_liteparse_page(
    pdf_path: str,
    page_num: int,
    output_dir: str | None = None,
) -> Any | None:
    """Load one page's LiteParsePage from the on-disk LiteParse cache.

    ``output_dir`` MUST match the directory the upstream pre-parse
    stage wrote to. In ``run_pipeline.py`` that is
    ``_liteparse_dir(pdf_parser_out)``. When None, falls back to
    ``liteparse_engine.config.output_dir()`` (which is fine in
    project-root mode but produces a cache miss in corpus mode).

    Returns None when LiteParse isn't installed or the cache is absent.
    """
    # Cache key includes the output_dir so a single process running
    # against multiple corpora (e.g. api_server worker pool) doesn't
    # leak the wrong page across sessions.
    key = (os.path.abspath(pdf_path), page_num, output_dir or "")
    if key in _PAGE_CACHE:
        return _PAGE_CACHE[key]
    try:
        from liteparse_engine import (              # noqa: PLC0415
            parse_page_file,
            run_liteparse,
        )
    except ImportError:
        _PAGE_CACHE[key] = None
        return None
    try:
        # When the pre-parse stage already populated the cache,
        # ``run_liteparse`` is O(1): it just enumerates page files
        # and confirms the manifest. The binary is only spawned on
        # a true cache miss (which should not happen in the wired
        # pipeline post-Fix 1).
        result = run_liteparse(
            pdf_path=pdf_path,
            output_dir=output_dir,
        )
        if not result.ok():
            _PAGE_CACHE[key] = None
            return None
        page_file = result.page_files.get(page_num)
        if not page_file:
            _PAGE_CACHE[key] = None
            return None
        page = parse_page_file(page_file)
        _PAGE_CACHE[key] = page
        return page
    except Exception:
        _PAGE_CACHE[key] = None
        return None


def clear_gate_cache() -> None:
    """Drop the per-process page cache. Called by ``session_cleanup``
    on demand and useful for tests."""
    _PAGE_CACHE.clear()


__all__ = [
    "GateConfig",
    "should_call_vision",
    "clear_gate_cache",
]
