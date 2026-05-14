"""Unit tests for :mod:`kpi_engine.period_parser`.

Twenty-one cases covering FY/AY/CY/RANGE/QUARTER and negative inputs.
Each canonical-form assertion is paired with type, start_year, end_year
checks to lock in the Indian fiscal-year convention (FYNNNN = year of
the closing March).
"""

from __future__ import annotations

import pytest

from kpi_engine.period_parser import parse_period, parse_periods


# ── Fiscal Year — single-period parses ──────────────────────────────────────

@pytest.mark.parametrize(
    "raw, canonical, sy, ey",
    [
        # 1. Bare FY long form.
        ("Revenue grew sharply in FY2024.", "FY2024", 2023, 2024),
        # 2. Bare FY short form.
        ("EBITDA for FY24 was higher.", "FY2024", 2023, 2024),
        # 3. FY hyphenated long: closing year wins.
        ("Results for FY 2022-23 were announced.", "FY2023", 2022, 2023),
        # 4. FY hyphenated, both years 4-digit.
        ("FY 2022-2023 saw record growth.", "FY2023", 2022, 2023),
        # 5. Bare hyphenated (no FY prefix).
        ("During 2022-23 the company expanded.", "FY2023", 2022, 2023),
        # 6. Period-end phrasing, "March 31, YYYY".
        ("As at March 31, 2024 the balance was strong.", "FY2024", 2023, 2024),
        # 7. Period-end phrasing, "31st March YYYY".
        ("Position as on 31st March 2024", "FY2024", 2023, 2024),
        # 8. Long phrase: "fiscal year ended ... 2024".
        ("For the fiscal year ended March 31, 2024", "FY2024", 2023, 2024),
        # 9. FY tick-quote short.
        ("Outlook for FY'25 remains strong.", "FY2025", 2024, 2025),
    ],
    ids=[
        "fy_long", "fy_short", "fy_hyphen_long", "fy_hyphen_4digit",
        "bare_hyphen", "march_comma", "march_31st", "phrase_ended",
        "fy_tick_short",
    ],
)
def test_parse_period_fiscal_year(raw: str, canonical: str, sy: int, ey: int) -> None:
    p = parse_period(raw)
    assert p is not None
    assert p["type"] == "FY"
    assert p["canonical"] == canonical
    assert p["start_year"] == sy
    assert p["end_year"] == ey


# ── Quarters ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "raw, q, canonical",
    [
        # 10. "Q3 FY24"
        ("Reported in Q3 FY24", 3, "Q3FY2024"),
        # 11. "Q1FY2025" no spaces.
        ("Q1FY2025 outlook", 1, "Q1FY2025"),
        # 12. "FY24 Q3" tail form.
        ("Margins held in FY24 Q3.", 3, "Q3FY2024"),
    ],
    ids=["q3_fy24", "q1_fy2025_compact", "fy24_q3_tail"],
)
def test_parse_period_quarter(raw: str, q: int, canonical: str) -> None:
    p = parse_period(raw)
    assert p is not None
    assert p["type"] == "QUARTER"
    assert p["quarter"] == q
    assert p["canonical"] == canonical


# ── Half-year and N-month ranges ────────────────────────────────────────────

@pytest.mark.parametrize(
    "raw, canonical",
    [
        # 13. "H1FY24"
        ("H1FY24 revenue was lower.", "H1FY2024"),
        # 14. "H2 FY 2025"
        ("H2 FY 2025 was a strong period.", "H2FY2025"),
        # 15. "9MFY24"
        ("9MFY24 EBITDA margin", "9MFY2024"),
    ],
    ids=["h1", "h2_long", "nine_month"],
)
def test_parse_period_range(raw: str, canonical: str) -> None:
    p = parse_period(raw)
    assert p is not None
    assert p["type"] == "RANGE"
    assert p["canonical"] == canonical


# ── Calendar year and Assessment year ───────────────────────────────────────

def test_parse_period_calendar_year() -> None:
    # 16. "CY2023" — calendar year, no fiscal mapping.
    p = parse_period("Compared with CY2023 baseline.")
    assert p is not None
    assert p["type"] == "CY"
    assert p["canonical"] == "CY2023"
    assert p["start_year"] == 2023
    assert p["end_year"] == 2023


def test_parse_period_assessment_year() -> None:
    # 17. "AY24" — assessment year (Indian tax convention).
    p = parse_period("Tax computed for AY24")
    assert p is not None
    assert p["type"] == "AY"
    assert p["canonical"] == "AY2024"


# ── Negative cases ──────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "raw",
    [
        # 18. Empty string.
        "",
        # 19. No period reference at all.
        "The company manufactures generic formulations.",
        # 20. Implausible 4-digit number that is not a year (e.g. PIN code).
        "PIN code 4001-23 routes here.",
    ],
    ids=["empty", "no_period", "noise_number"],
)
def test_parse_period_returns_none(raw: str) -> None:
    assert parse_period(raw) is None


# ── parse_periods (multi-match) ─────────────────────────────────────────────

def test_parse_periods_returns_all_in_order() -> None:
    # 21. Sentence with FY24 and FY25 — both must come back, in order.
    text = "Revenue rose from FY24 to FY25 by 12%."
    out = parse_periods(text)
    canonicals = [p["canonical"] for p in out]
    assert "FY2024" in canonicals
    assert "FY2025" in canonicals
    # Order: FY24 appears before FY25 in the source string.
    assert canonicals.index("FY2024") < canonicals.index("FY2025")
