"""Tests for the confidence default in ``validate_and_fill`` (vision_engine)."""

from __future__ import annotations

import pytest

from vision_engine.processors.result_parser import validate_and_fill


def test_confidence_defaults_to_0_when_response_is_empty():
    """Truly empty responses keep confidence=0 — they're indistinguishable from failure."""
    out = validate_and_fill({})
    assert out["confidence"] == 0.0


def test_confidence_defaults_to_0_7_when_content_present_but_field_missing():
    """When the model returned content but omitted ``confidence``, default to 0.7
    instead of 0.0 — otherwise we'd display ``conf=0.00`` for valid extractions."""
    out = validate_and_fill({
        "type":  "pie_chart",
        "title": "Patient counts",
        "key_values": [{"label": "A", "value": "10"}],
    })
    assert out["confidence"] == 0.7
    assert out["type"] == "pie_chart"


def test_explicit_zero_confidence_with_content_is_bumped():
    """If the model gives confidence=0 but also gives real content, treat it as
    a default-value mistake and bump to 0.7."""
    out = validate_and_fill({
        "type": "pie_chart",
        "key_values": [{"label": "Asia", "value": "20%"}],
        "confidence": 0.0,
    })
    assert out["confidence"] == 0.7


def test_explicit_high_confidence_preserved():
    out = validate_and_fill({
        "type": "bar_chart",
        "title": "Q4",
        "confidence": 0.92,
    })
    assert out["confidence"] == pytest.approx(0.92)


def test_invalid_confidence_falls_back_when_content_present():
    out = validate_and_fill({
        "type": "pie_chart",
        "title": "X",
        "confidence": "not-a-number",
    })
    assert out["confidence"] == 0.7


def test_explicit_low_but_nonzero_confidence_preserved():
    out = validate_and_fill({
        "type": "pie_chart",
        "title": "X",
        "confidence": 0.4,
    })
    assert out["confidence"] == pytest.approx(0.4)
