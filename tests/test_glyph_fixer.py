"""Unit tests for :mod:`pdf_parser.utils.glyph_fixer`.

Twelve cases: six positive (J should become ₹) and six negative (J must
be left alone). All cases are drawn from realistic Indian-AR text shapes.
"""

from __future__ import annotations

import pytest

from pdf_parser.utils.glyph_fixer import fix_rupee_glyphs


# ── Positive cases — J must be replaced with ₹ ─────────────────────────────

@pytest.mark.parametrize(
    "raw, expected",
    [
        # 1. Plain "J 1,234 Cr" form.
        ("Net revenue grew to J 1,234 Cr in FY24.",
         "Net revenue grew to ₹ 1,234 Cr in FY24."),
        # 2. No space between J and the digit.
        ("Total expenses J2,345.6 Mn",
         "Total expenses ₹2,345.6 Mn"),
        # 3. Negative value in parens — "J(2,345.6)".
        ("Loss reported: J(2,345.6) Cr",
         "Loss reported: ₹(2,345.6) Cr"),
        # 4. Explicit minus sign — "J -50".
        ("Adjustment of J -50 lakh recorded",
         "Adjustment of ₹ -50 lakh recorded"),
        # 5. J directly followed by a unit token (no number in between).
        ("Capex spend in J Crore terms only",
         "Capex spend in ₹ Crore terms only"),
        # 6. Multiple occurrences in the same line.
        ("Revenue J 100 Cr, EBITDA J 25 Cr, PAT J 12 Cr.",
         "Revenue ₹ 100 Cr, EBITDA ₹ 25 Cr, PAT ₹ 12 Cr."),
    ],
    ids=[
        "plain_space_digit",
        "no_space_digit",
        "paren_negative",
        "minus_sign",
        "unit_only",
        "multiple_occurrences",
    ],
)
def test_glyph_fixer_replaces_in_currency_context(raw: str, expected: str) -> None:
    assert fix_rupee_glyphs(raw) == expected


# ── Negative cases — J must NOT be replaced ────────────────────────────────

@pytest.mark.parametrize(
    "text",
    [
        # 1. Person's first name.
        "Jagdish Patel is the Chairman.",
        # 2. State abbreviation with ampersand.
        "Plant located in J&K region.",
        # 3. Middle initial in a name.
        "Mr. Rajiv J. Patel signed the MoA.",
        # 4. J at sentence start before a non-numeric word.
        "Jurisdiction lies with Bombay High Court.",
        # 5. J followed by a letter that happens to look unit-ish.
        "Junior management roles increased.",
        # 6. Idempotence — running the fixer on already-fixed text changes nothing.
        "Revenue ₹ 100 Cr was reported.",
    ],
    ids=[
        "name_jagdish",
        "state_jandk",
        "middle_initial",
        "sentence_start_word",
        "junior_word",
        "idempotent_already_fixed",
    ],
)
def test_glyph_fixer_leaves_non_currency_J_alone(text: str) -> None:
    assert fix_rupee_glyphs(text) == text


# ── Edge cases ─────────────────────────────────────────────────────────────

def test_glyph_fixer_handles_empty_string() -> None:
    assert fix_rupee_glyphs("") == ""


def test_glyph_fixer_handles_no_J_in_text() -> None:
    s = "Revenue ₹ 100 crore in FY24"
    assert fix_rupee_glyphs(s) is s or fix_rupee_glyphs(s) == s


def test_glyph_fixer_is_idempotent() -> None:
    raw = "Net revenue J 1,234 Cr"
    once = fix_rupee_glyphs(raw)
    twice = fix_rupee_glyphs(once)
    assert once == twice
