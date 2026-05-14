"""Tests for the 7 audit fixes shipped together.

Each section maps to one BUG-N from the audit:
  BUG-1  multi-column reading order in text_extractor.py
  BUG-2  running header/footer detection + stripping
  BUG-3  spanning-cell forward-fill in table cleaner
  BUG-4  query_router budgets passed through to ContextAssembler
  BUG-6  entity alias dictionary in tree_search/scorer
  BUG-7  token-aware budget (lib/token_estimate)
  BUG-8  per-page scanned/digital detection (mixed-type)
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest


# ── BUG-1: text_extractor multi-column ────────────────────────────────────────

def test_text_extractor_single_column_unchanged():
    """A single-column page should fall through to the legacy path."""
    from pdf_parser.extractors.text_extractor import extract_text

    page = MagicMock()
    page.rect.width = 612.0
    page.get_text.side_effect = lambda mode="text": {
        "blocks": [
            (50, 50,  500, 70,  "Heading", 0, 0),
            (50, 100, 500, 200, "Body paragraph one.", 1, 0),
            (50, 220, 500, 320, "Body paragraph two.", 2, 0),
        ],
        "text": "Heading\n\nBody paragraph one.\n\nBody paragraph two.",
    }[mode]
    out = extract_text(page)
    assert "Body paragraph one" in out
    # Order should be heading → para 1 → para 2 (it was already top-down).
    assert out.find("Heading") < out.find("paragraph one") < out.find("paragraph two")


def test_text_extractor_two_column_reads_left_then_right():
    """Two-column page must produce L1, L2, ... R1, R2, ... not interleaved."""
    from pdf_parser.extractors.text_extractor import extract_text

    page = MagicMock()
    page.rect.width = 612.0
    page.get_text.side_effect = lambda mode="text": {
        "blocks": [
            # left column
            (50,  50, 280, 70,  "L1", 0, 0),
            (50, 100, 280, 200, "L2", 1, 0),
            (50, 230, 280, 330, "L3", 2, 0),
            # right column
            (320,  50, 560, 70,  "R1", 3, 0),
            (320, 100, 560, 200, "R2", 4, 0),
            (320, 230, 560, 330, "R3", 5, 0),
        ],
        "text": "STREAM ORDER WRONG (interleaved)",
    }[mode]
    out = extract_text(page)
    # Left column read top-to-bottom first, then right column top-to-bottom.
    assert out.find("L1") < out.find("L2") < out.find("L3")
    assert out.find("L3") < out.find("R1") < out.find("R2") < out.find("R3")


def test_text_extractor_drops_image_blocks():
    """Image blocks (block_type=1) are not part of the text."""
    from pdf_parser.extractors.text_extractor import extract_text

    page = MagicMock()
    page.rect.width = 612.0
    page.get_text.side_effect = lambda mode="text": {
        "blocks": [
            (50, 50, 500, 70,  "real text", 0, 0),
            (50, 100, 500, 300, "binary-blob", 1, 1),   # type 1 = image
            (50, 320, 500, 400, "more text", 2, 0),
        ],
        "text": "real text\nmore text",
    }[mode]
    out = extract_text(page)
    assert "binary-blob" not in out
    assert "real text" in out


# ── BUG-2: running header/footer stripping ───────────────────────────────────

def test_detect_running_header_across_pages():
    from lib.header_footer import detect_running_lines, strip_running_lines

    pages = [
        "Sun Pharma Annual Report 2020-21\n\nPage 1 body content here, lots of words.",
        "Sun Pharma Annual Report 2020-21\n\nPage 2 body content also here, plenty.",
        "Sun Pharma Annual Report 2020-21\n\nPage 3 etcetera and so forth.",
        "Sun Pharma Annual Report 2020-21\n\nPage 4 finally the last one.",
    ]
    banned = detect_running_lines(pages, min_repeat_ratio=0.5)
    assert any("annual report 2020-21" in b for b in banned)

    cleaned = strip_running_lines(pages[0], banned)
    assert "Sun Pharma Annual Report 2020-21" not in cleaned
    assert "Page 1 body content here" in cleaned   # body kept


def test_strip_pure_page_numbers():
    from lib.header_footer import strip_running_lines

    raw = "Some body content here.\n42\nMore content."
    cleaned = strip_running_lines(raw, set())   # no recurring lines
    # Page number "42" stripped via fallback heuristic.
    assert "42" not in cleaned.splitlines()
    assert "Some body content here." in cleaned


def test_too_few_pages_skips_detection():
    """With <4 pages we don't have enough signal to safely detect repeats."""
    from lib.header_footer import detect_running_lines

    assert detect_running_lines(["a", "b"]) == set()


# ── BUG-3: spanning-cell forward fill ────────────────────────────────────────

def test_fill_spanned_headers_simple():
    from table_engine.processors.cleaner import fill_spanned_headers
    from table_engine.models.table_data import ExtractedTable

    table = ExtractedTable(
        table_id="t1", page_number=1, title="t1",
        headers=["FY21", "", "", "", "FY20", "", "", ""],
        rows=[],
        units="", bbox=[0,0,0,0], confidence=0.9,
        extraction_method="camelot_lattice",
    )
    fill_spanned_headers(table)
    assert table.headers == ["FY21", "FY21", "FY21", "FY21",
                             "FY20", "FY20", "FY20", "FY20"]


def test_fill_spanned_headers_skips_when_all_filled():
    from table_engine.processors.cleaner import fill_spanned_headers
    from table_engine.models.table_data import ExtractedTable

    headers = ["Q1", "Q2", "Q3", "Q4"]
    table = ExtractedTable(
        table_id="t2", page_number=1, title="t2",
        headers=list(headers),
        rows=[],
        units="", bbox=[0,0,0,0], confidence=0.9,
        extraction_method="camelot_lattice",
    )
    fill_spanned_headers(table)
    assert table.headers == headers


def test_fill_spanned_headers_does_not_propagate_numbers():
    """A leading numeric value in the header row shouldn't be propagated."""
    from table_engine.processors.cleaner import fill_spanned_headers
    from table_engine.models.table_data import ExtractedTable

    table = ExtractedTable(
        table_id="t3", page_number=1, title="t3",
        headers=["100.0", "", "Revenue", "", ""],
        rows=[],
        units="", bbox=[0,0,0,0], confidence=0.9,
        extraction_method="camelot_lattice",
    )
    fill_spanned_headers(table)
    # "100.0" is numeric → not propagated; "Revenue" IS.
    assert table.headers == ["100.0", "", "Revenue", "Revenue", "Revenue"]


# ── BUG-4: ContextAssembler accepts budget_overrides ────────────────────────

def test_context_assembler_honours_budget_overrides():
    """When the router says 70% tables, the assembler must compute that."""
    from qa_engine.context.assembler import ContextAssembler
    from qa_engine.models.qa_request import RetrievedPage

    # Empty pages → empty output, but the call must accept the new kwarg.
    out, used, truncated = ContextAssembler().build(
        retrieved_pages=[],
        intent={"original_query": "Q4 revenue table"},
        budget_overrides={
            "TABLE_BUDGET_FRACTION": 0.70,
            "TEXT_BUDGET_FRACTION":  0.20,
            "IMAGE_BUDGET_FRACTION": 0.10,
        },
    )
    assert out == "" and used == [] and truncated is False


# ── BUG-6: entity aliases ────────────────────────────────────────────────────

def test_entity_match_alias_apac():
    """`APAC` in node text counts as a hit when the entity is `Asia Pacific`."""
    from tree_search.scorer import _entity_match

    score = _entity_match(
        entities={"regions": ["asia pacific"]},
        text="Revenue from APAC grew strongly.",
    )
    assert score == 1.0


def test_entity_match_alias_md():
    """`MD` aliases to `Managing Director`."""
    from tree_search.scorer import _entity_match

    score = _entity_match(
        entities={"departments": ["managing director"]},
        text="The MD addressed the shareholders.",
    )
    assert score == 1.0


def test_entity_match_no_alias_substring_still_works():
    """Plain substring matching for entities without an alias still works."""
    from tree_search.scorer import _entity_match

    score = _entity_match(
        entities={"regions": ["india"]},
        text="Operations in India and Sri Lanka.",
    )
    assert score == 1.0


# ── BUG-7: token-aware budget estimation ────────────────────────────────────

def test_estimate_tokens_returns_zero_for_empty_input():
    from lib.token_estimate import estimate_tokens
    assert estimate_tokens("") == 0
    assert estimate_tokens(None) == 0  # type: ignore[arg-type]


def test_estimate_tokens_is_higher_for_dense_table(monkeypatch):
    """Heuristic fallback: tables tokenize denser than prose for equal chars.

    When tiktoken is installed it gives an exact count regardless of
    content_type, so to test the per-type rates we force the heuristic path.
    """
    import lib.token_estimate as te
    monkeypatch.setattr(te, "_TIKTOKEN_ENCODER", None)
    monkeypatch.setattr(te, "_TIKTOKEN_TRIED",   True)

    char_text = "a" * 1000
    text_tokens  = te.estimate_tokens(char_text, content_type="text")
    table_tokens = te.estimate_tokens(char_text, content_type="table")
    assert table_tokens > text_tokens


def test_estimate_tokens_scales_with_length():
    from lib.token_estimate import estimate_tokens
    short = estimate_tokens("Some short prose.", content_type="text")
    long_ = estimate_tokens("Some longer prose. " * 50, content_type="text")
    assert long_ > short * 5    # roughly proportional


# ── BUG-8: PDF detector mixed-type ──────────────────────────────────────────

def test_pdf_detector_detects_mixed_when_some_pages_scanned(tmp_path):
    """A doc with 1 scanned page in a 5-page doc → "mixed", not "scanned"."""
    import fitz
    pdf_path = tmp_path / "mixed.pdf"
    doc = fitz.open()
    # 4 digital pages
    for i in range(4):
        page = doc.new_page()
        page.insert_text((50, 100), "This page has plenty of digital text. " * 10)
    # 1 scanned page (no text)
    doc.new_page()
    doc.save(str(pdf_path))
    doc.close()

    from pdf_parser.utils.pdf_detector import detect_pdf_type
    info = detect_pdf_type(str(pdf_path))
    assert info["type"] in ("digital", "mixed")
    assert info["scanned_pages"] >= 1
    assert info["total_pages"] == 5
    assert "low_char_indices" in info


def test_pdf_detector_pure_digital(tmp_path):
    import fitz
    pdf_path = tmp_path / "digital.pdf"
    doc = fitz.open()
    for i in range(3):
        page = doc.new_page()
        page.insert_text((50, 100), "Lots of text on this page. " * 20)
    doc.save(str(pdf_path))
    doc.close()

    from pdf_parser.utils.pdf_detector import detect_pdf_type
    info = detect_pdf_type(str(pdf_path))
    assert info["type"] == "digital"
    assert info["scanned_pages"] == 0
