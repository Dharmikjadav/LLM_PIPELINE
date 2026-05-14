"""Tests for the metadata extractor + lookup layer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pdf_parser.extractors.metadata_extractor import (
    extract_metadata_fields,
    extract_metadata_from_blocks,
)
from lib.metadata_lookup import (
    lookup,
    looks_like_metadata_query,
    list_all_fields,
    _resolve_field,
)


# ── Extractor: shape-based regex ─────────────────────────────────────────────

def test_cin_pattern():
    text = "Corporate Identification Number: L24230MH1993PLC075438"
    out = extract_metadata_fields(text)
    assert out["CIN"] == "L24230MH1993PLC075438"


def test_gstin_pattern():
    text = "GSTIN: 27AAACS5078E1Z3"
    out = extract_metadata_fields(text)
    assert out["GSTIN"] == "27AAACS5078E1Z3"


def test_pan_pattern():
    text = "PAN: AAACS5078E"
    out = extract_metadata_fields(text)
    assert out["PAN"] == "AAACS5078E"


def test_isin_pattern():
    text = "ISIN: INE044A01036"
    out = extract_metadata_fields(text)
    assert out["ISIN"] == "INE044A01036"


def test_scrip_code_pattern():
    text = "BSE: Scrip Code 524715"
    out = extract_metadata_fields(text)
    assert out["Scrip Code"] == "524715"


def test_scrip_symbol_pattern():
    text = "NSE Symbol: SUNPHARMA"
    out = extract_metadata_fields(text)
    assert out["Scrip Symbol"] == "SUNPHARMA"


def test_email_pattern():
    text = "Investor relations: investor.relations@sunpharma.com"
    out = extract_metadata_fields(text)
    assert out["Email"] == "investor.relations@sunpharma.com"


def test_website_pattern():
    text = "Website: www.sunpharma.com"
    out = extract_metadata_fields(text)
    assert "sunpharma.com" in out["Website"]


# ── Extractor: label-anchored ────────────────────────────────────────────────

def test_label_anchored_registered_office():
    text = "Registered Office: Sun House, Plot 201 B/1, Mumbai 400063"
    out = extract_metadata_fields(text)
    # The label-anchored capture trims at first heavy whitespace gap.
    assert "Sun House" in out.get("Registered Office", "")


def test_label_anchored_chairman():
    text = "Chairman: Mr. Israel Makov"
    out = extract_metadata_fields(text)
    assert "Israel Makov" in out.get("Chairman", "")


def test_no_match_returns_empty():
    out = extract_metadata_fields("This is just a paragraph with nothing structured.")
    assert out == {}


# ── extract_metadata_from_blocks accepts dicts AND objects ───────────────────

class _FakeBlock:
    """Stand-in for the LayoutBlock attribute-style object."""
    def __init__(self, text: str): self.text = text


def test_blocks_dicts_and_objects():
    blocks = [
        {"text": "CIN: L24230MH1993PLC075438"},      # dict
        _FakeBlock("Scrip Code: 524715"),             # object
        {"text": ""},                                  # empty
        {},                                            # missing key
    ]
    out = extract_metadata_from_blocks(blocks)
    assert out["CIN"] == "L24230MH1993PLC075438"
    assert out["Scrip Code"] == "524715"


# ── Query trigger heuristic ──────────────────────────────────────────────────

@pytest.mark.parametrize("query", [
    "what is the CIN?",
    "Give me CIN number",
    "What is GST number?",
    "scrip code please",
    "tell me the email address",
    "find the website",
])
def test_query_recognised_as_metadata(query):
    assert looks_like_metadata_query(query) is True


@pytest.mark.parametrize("query", [
    "explain Asia revenue growth in detail",
    "summarise the financial highlights for last decade",
])
def test_long_topical_query_not_metadata(query):
    assert looks_like_metadata_query(query) is False


# ── Field resolution ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("query, expected", [
    ("what is the CIN?",            "CIN"),
    ("give me the scrip code",      "Scrip Code"),
    ("nse ticker?",                 "Scrip Symbol"),
    ("gstin please",                "GSTIN"),
    ("registered office address?",  "Registered Office"),
    ("email id of the company",     "Email"),
])
def test_resolve_field(query, expected):
    assert _resolve_field(query) == expected


def test_resolve_field_no_match():
    assert _resolve_field("what is the meaning of life") is None


# ── End-to-end lookup against a fake pages_dir ───────────────────────────────

def _seed_pages_dir(tmp_path: Path, pages: list[dict]) -> Path:
    """Create a pages_dir with json/page_NNN.json files for testing."""
    json_dir = tmp_path / "json"
    json_dir.mkdir()
    for p in pages:
        path = json_dir / f"page_{p['page_number']:03d}.json"
        path.write_text(json.dumps(p), encoding="utf-8")
    return tmp_path


def test_lookup_finds_cin(tmp_path):
    pages_dir = _seed_pages_dir(tmp_path, [
        {"page_number": 1, "raw_text": "...", "metadata": {
            "fields": {"CIN": "L24230MH1993PLC075438"}}},
        {"page_number": 2, "raw_text": "...", "metadata": {}},
    ])
    hit = lookup("What is the CIN?", pages_dir=str(pages_dir))
    assert hit is not None
    assert hit.field == "CIN"
    assert hit.value == "L24230MH1993PLC075438"
    assert hit.page_number == 1
    assert hit.confidence == 0.95


def test_lookup_returns_none_when_field_absent(tmp_path):
    pages_dir = _seed_pages_dir(tmp_path, [
        {"page_number": 1, "raw_text": "...", "metadata": {
            "fields": {"Scrip Code": "524715"}}},
    ])
    hit = lookup("What is the GSTIN?", pages_dir=str(pages_dir))
    assert hit is None


def test_lookup_returns_none_for_topical_query(tmp_path):
    pages_dir = _seed_pages_dir(tmp_path, [
        {"page_number": 1, "metadata": {"fields": {"CIN": "L24230MH1993PLC075438"}}},
    ])
    hit = lookup("Tell me about COVID-19 response and corporate continuity",
                 pages_dir=str(pages_dir))
    assert hit is None   # filtered out at the trigger-keyword stage


def test_list_all_fields(tmp_path):
    pages_dir = _seed_pages_dir(tmp_path, [
        {"page_number": 1, "metadata": {"fields": {
            "CIN": "L24230MH1993PLC075438", "Scrip Code": "524715"}}},
        {"page_number": 256, "metadata": {"fields": {"Email": "ir@x.com"}}},
    ])
    out = list_all_fields(pages_dir=str(pages_dir))
    assert (1, "L24230MH1993PLC075438") in out["CIN"]
    assert (1, "524715") in out["Scrip Code"]
    assert (256, "ir@x.com") in out["Email"]
