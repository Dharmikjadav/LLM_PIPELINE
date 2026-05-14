"""Tests for ``pdf_parser.page_classifier`` — the fast pre-pass."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pdf_parser.page_classifier import (
    PageClassification,
    _classify_page,
    _count_orthogonal_lines,
    classify_pdf_pages,
    load_classification,
    pages_needing,
    save_classification,
    summarize_classification,
)


# ── Heuristic helpers ────────────────────────────────────────────────────────

def test_count_orthogonal_lines_counts_horizontal_and_vertical():
    """Build synthetic drawings with H + V lines and confirm both are counted."""
    class _P:
        def __init__(self, x, y): self.x, self.y = x, y

    drawings = [
        {"items": [
            ("l", _P(0, 100), _P(500, 100)),    # horizontal, len=500 → counts
            ("l", _P(50, 0),  _P(50, 400)),     # vertical, len=400 → counts
            ("l", _P(0, 0),   _P(5, 5)),        # diagonal short → ignored
            ("l", _P(0, 200), _P(20, 200)),     # too short → ignored
        ]},
    ]
    h, v = _count_orthogonal_lines(drawings)
    assert h == 1
    assert v == 1


def test_count_orthogonal_ignores_curves_and_bad_items():
    drawings = [
        {"items": [
            ("c", "anything"),                   # curve, not a line
            None,                                 # bad item
            ("l",),                               # too short tuple
        ]},
    ]
    assert _count_orthogonal_lines(drawings) == (0, 0)


# ── Per-page classification heuristic ───────────────────────────────────────

def _fake_page(*, text: str = "", n_images: int = 0,
               drawings: list[dict] | None = None) -> MagicMock:
    p = MagicMock()
    p.get_text.return_value = text
    p.get_images.return_value = [object()] * n_images
    p.get_drawings.return_value = drawings or []
    return p


def test_classify_text_page():
    page = _fake_page(text="x" * 5000)
    cls = _classify_page(page, page_num=1)
    assert cls.type == "text"
    assert cls.needs_ocr is False
    assert cls.needs_vision is False
    assert cls.needs_table_extraction is False


def test_classify_scanned_page():
    page = _fake_page(text="", n_images=1)        # no text + has image
    cls = _classify_page(page, page_num=2)
    assert cls.type == "scanned"
    # OCR was removed from the pipeline — sparse pages are now routed to
    # vision instead of OCR. needs_ocr stays False on every page.
    assert cls.needs_ocr is False
    assert cls.needs_vision is True


def test_classify_chart_page_via_drawings():
    drawings = [{"items": [("l", MagicMock(x=0, y=0), MagicMock(x=10, y=10))]} for _ in range(40)]
    page = _fake_page(text="x" * 200, n_images=0, drawings=drawings)
    cls = _classify_page(page, page_num=3)
    # Many drawings + no images + no orthogonal grid → chart
    assert cls.type == "chart"
    assert cls.needs_vision is True


def test_classify_table_page_via_grid():
    """Many H+V orthogonal lines → ruled grid → table."""
    class _P:
        def __init__(self, x, y): self.x, self.y = x, y
    h_lines = [("l", _P(0, y), _P(500, y)) for y in range(0, 400, 30)]    # ~13 H
    v_lines = [("l", _P(x, 0), _P(x, 400)) for x in range(0, 500, 30)]    # ~17 V
    drawings = [{"items": h_lines + v_lines}]
    page = _fake_page(text="some header text " * 30, drawings=drawings)
    cls = _classify_page(page, page_num=4)
    assert cls.has_grid is True
    assert cls.type == "table"
    assert cls.needs_table_extraction is True


def test_classify_mixed_page():
    page = _fake_page(text="x" * 5000, n_images=2)
    cls = _classify_page(page, page_num=5)
    # text-heavy + image present, no chart-level drawings → mixed → vision yes
    assert cls.type == "mixed"
    assert cls.needs_vision is True


# ── classify_pdf_pages errors are non-fatal ─────────────────────────────────

def test_classify_pdf_pages_returns_empty_on_missing_pdf():
    out = classify_pdf_pages("/nonexistent/file.pdf")
    assert out == []


# ── Persistence ──────────────────────────────────────────────────────────────

def test_save_load_round_trip(tmp_path: Path):
    classifications = [
        PageClassification(page_number=1, type="text",  text_chars=2000,
                           image_count=0, drawing_count=2, has_grid=False,
                           needs_ocr=False, needs_vision=False,
                           needs_table_extraction=False),
        PageClassification(page_number=2, type="chart", text_chars=400,
                           image_count=0, drawing_count=80, has_grid=False,
                           needs_ocr=False, needs_vision=True,
                           needs_table_extraction=False),
    ]
    save_classification(str(tmp_path), classifications)

    out = load_classification(str(tmp_path))
    assert out is not None
    assert set(out) == {1, 2}
    assert out[2].type == "chart"
    assert out[2].needs_vision is True


def test_load_classification_returns_none_when_missing(tmp_path: Path):
    assert load_classification(str(tmp_path)) is None


# ── Helpers used by run_pipeline.py ─────────────────────────────────────────

def test_pages_needing_filters_correctly():
    classifications = [
        PageClassification(page_number=1, type="text",   text_chars=2000,
                           image_count=0, drawing_count=2, has_grid=False,
                           needs_ocr=False, needs_vision=False, needs_table_extraction=False),
        PageClassification(page_number=2, type="chart",  text_chars=400,
                           image_count=0, drawing_count=80, has_grid=False,
                           needs_ocr=False, needs_vision=True, needs_table_extraction=False),
        PageClassification(page_number=3, type="table",  text_chars=400,
                           image_count=0, drawing_count=80, has_grid=True,
                           needs_ocr=False, needs_vision=False, needs_table_extraction=True),
        PageClassification(page_number=4, type="scanned",text_chars=0,
                           image_count=1, drawing_count=2, has_grid=False,
                           needs_ocr=True,  needs_vision=False, needs_table_extraction=False),
    ]
    assert pages_needing(classifications, "vision") == [2]
    assert pages_needing(classifications, "tables") == [3]
    assert pages_needing(classifications, "ocr") == [4]


def test_pages_needing_unknown_capability_raises():
    with pytest.raises(ValueError):
        pages_needing([], "nonsense")


def test_summarize_classification_counts():
    classifications = [
        PageClassification(page_number=i, type=t, text_chars=0, image_count=0,
                           drawing_count=0, has_grid=False, needs_ocr=False,
                           needs_vision=False, needs_table_extraction=False)
        for i, t in enumerate(["text", "text", "chart", "table", "text"], start=1)
    ]
    summary = summarize_classification(classifications)
    assert summary == {"text": 3, "chart": 1, "table": 1}
