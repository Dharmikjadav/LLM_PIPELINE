"""Tests for ``lib.json_repair.extract_json`` — the shared LLM-output parser."""

from __future__ import annotations

import pytest

from lib.json_repair import extract_json


# ── Happy paths ──────────────────────────────────────────────────────────────

def test_clean_object():
    assert extract_json('{"a": 1, "b": 2}') == {"a": 1, "b": 2}


def test_clean_array():
    assert extract_json('[1, 2, 3]') == [1, 2, 3]


def test_array_of_objects():
    assert extract_json('[{"x": 1}, {"x": 2}]') == [{"x": 1}, {"x": 2}]


def test_returns_none_on_empty_input():
    assert extract_json("") is None
    assert extract_json(None) is None
    assert extract_json("   ") is None


# ── Repair: prose wrapping ───────────────────────────────────────────────────

def test_prose_wrapped_object():
    raw = 'Here is the result: {"toc_detected": "yes"} based on my analysis.'
    assert extract_json(raw) == {"toc_detected": "yes"}


def test_prose_wrapped_array():
    raw = 'Sure thing: [{"a": 1}, {"a": 2}] hope that helps!'
    assert extract_json(raw) == [{"a": 1}, {"a": 2}]


# ── Repair: markdown fences ──────────────────────────────────────────────────

def test_markdown_fence_with_json_marker():
    raw = "```json\n{\"ok\": true}\n```"
    assert extract_json(raw) == {"ok": True}


def test_markdown_fence_without_marker():
    raw = "```\n{\"ok\": true}\n```"
    assert extract_json(raw) == {"ok": True}


# ── Repair: malformed JSON ───────────────────────────────────────────────────

def test_trailing_commas():
    raw = '{"items": [1, 2, 3,], "name": "x",}'
    assert extract_json(raw) == {"items": [1, 2, 3], "name": "x"}


def test_python_literals_replaced():
    raw = '{"value": None, "flag": True, "off": False}'
    assert extract_json(raw) == {"value": None, "flag": True, "off": False}


def test_missing_comma_between_objects():
    raw = '[{"a": 1}{"a": 2}]'
    assert extract_json(raw) == [{"a": 1}, {"a": 2}]


def test_smart_quotes_normalised():
    raw = '{“title”: “Hello”}'
    assert extract_json(raw) == {"title": "Hello"}


# ── Vision-engine regression: the actual failing input from the user ─────────

def test_vision_array_wrapping_failing_input():
    """The real input that broke vision_engine before this fix.

    llava returned a one-element array around the chart object. The old
    parser only looked for ``{...}`` and matched the inner brace pair —
    losing the outer array wrapping. extract_json must now return the
    array (caller unwraps).
    """
    raw = '\n [\n  { "type": "pie_chart", "title": "Business Responsibility Report", "summary": "demo", "key_values": [], "insights": [], "confidence": 0.8 }\n ]'
    parsed = extract_json(raw)
    assert isinstance(parsed, list)
    assert len(parsed) == 1
    assert parsed[0]["type"] == "pie_chart"
    assert parsed[0]["confidence"] == 0.8


# ── Failure mode: never raises ───────────────────────────────────────────────

def test_completely_garbled_returns_none():
    """Even total garbage must return None, not raise."""
    raw = "this is not json at all <<<>>> ###"
    assert extract_json(raw) is None


# ── Vision-engine regressions: placeholder ellipses and truncated streams ────

def test_array_with_literal_ellipsis_placeholder():
    """The model emits ``...`` as a literal "and so on" token."""
    raw = '\n [\n  { "type": "pie_chart", "title": "Patient" },\n  ...\n ]'
    parsed = extract_json(raw)
    assert isinstance(parsed, list)
    # The complete object survives the ellipsis stripping.
    assert any(o.get("type") == "pie_chart" for o in parsed if isinstance(o, dict))


def test_array_with_inline_ellipsis_between_items():
    raw = '[ {"a": 1}, ..., {"a": 2} ]'
    parsed = extract_json(raw)
    assert isinstance(parsed, list)
    assert {o.get("a") for o in parsed if isinstance(o, dict)} == {1, 2}


def test_object_with_inline_ellipsis_between_keys():
    raw = '{ "a": 1, ..., "b": 2 }'
    parsed = extract_json(raw)
    assert isinstance(parsed, dict)
    assert parsed == {"a": 1, "b": 2}


def test_truncated_stream_salvages_first_complete_object():
    """The model timed out / hit max_tokens mid-second-object."""
    raw = (
        '[\n'
        '  { "type": "pie_chart", "title": "Global R&D Spend", '
        '"summary": "A pie chart...", "confidence": 0.8 },\n'
        '  { "type": "bar_chart", "title": "Global R&D Spend as a Percentage of '
        # NOTE: response is cut off here — no closing quote, no comma, no ]
    )
    parsed = extract_json(raw)
    # The first complete object is recoverable even though the array isn't closed.
    assert parsed is not None
    if isinstance(parsed, list):
        first = parsed[0]
    else:
        first = parsed
    assert first["type"] == "pie_chart"
    assert "Global R&D Spend" in first["title"]


def test_truncated_after_one_complete_object_returns_dict():
    """When salvage finds exactly one object, it's returned as a dict (not list)."""
    raw = '[ { "type": "pie_chart", "title": "X" }, { "type": "incomp'
    parsed = extract_json(raw)
    assert isinstance(parsed, dict)
    assert parsed["type"] == "pie_chart"


# ── Vision result_parser uses the repair correctly ──────────────────────────

def test_vision_result_parser_handles_array_input():
    """End-to-end: vision_engine.parse_vision_response unwraps array → dict."""
    from vision_engine.processors.result_parser import parse_vision_response

    raw = '[{"type": "bar_chart", "title": "Q4", "summary": "...", "key_values": [], "insights": [], "confidence": 0.7}]'
    result = parse_vision_response(raw)
    assert isinstance(result, dict)
    assert result["type"] == "bar_chart"
    assert result["confidence"] == 0.7


# ── pageindex_core back-compat: returns {} on failure (not None) ─────────────

def test_pageindex_core_extract_json_preserves_empty_dict_contract():
    """pageindex_core wraps the shared extractor to keep returning {} on
    failure so VectifyAI-ported callers (which use ``result.get(...)``) work."""
    from pageindex_core.utils import extract_json as pc_extract

    assert pc_extract("garbage") == {}
    assert pc_extract("") == {}
    assert pc_extract('{"ok": 1}') == {"ok": 1}
