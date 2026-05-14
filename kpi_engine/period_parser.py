"""Typed period parser for Indian financial reporting conventions.

The legacy :func:`kpi_engine.normalizer.parse_year` collapses every kind
of period — fiscal year, assessment year, calendar year, half-year,
quarter — to a single 4-digit string. That is enough for the existing
flat-catalog extractor but loses critical distinctions for sector-aware
KPI extraction:

* ``FY 2022-23`` and ``March 31, 2023`` both close in March 2023 and
  refer to the *same* fiscal year, but the legacy parser returns
  ``"2022"`` and ``"2023"`` respectively.
* ``H1FY24`` is a six-month range, not a year.
* ``Q3 FY24`` is a quarter, not a year.

This module exposes :func:`parse_period` and :func:`parse_periods` which
return a :class:`Period` ``TypedDict`` carrying the type, both bounding
years, the optional quarter, a canonical string (``"FY2024"``,
``"Q3FY2024"``, ``"H1FY2024"``, ``"CY2023"``), and the raw matched
substring for debugging.

The legacy :func:`kpi_engine.normalizer.parse_year` is **not** removed;
callers that don't need typed periods can keep using it.
"""

from __future__ import annotations

import re
from typing import Literal, TypedDict


class Period(TypedDict):
    """Typed result of period parsing.

    Attributes:
        type:        ``"FY"`` (fiscal year), ``"AY"`` (assessment year),
                     ``"CY"`` (calendar year), ``"RANGE"`` (half-year and
                     other multi-month spans within a fiscal year),
                     ``"QUARTER"``, or ``"UNKNOWN"``.
        start_year:  4-digit start year (calendar year of the period start).
                     For ``FY2024`` (1 Apr 2023 — 31 Mar 2024) this is 2023.
        end_year:    4-digit end year (calendar year of the period end).
                     For ``FY2024`` this is 2024.
        quarter:     ``1..4`` for ``QUARTER``, otherwise ``None``.
        canonical:   Stable canonical string. ``"FY2024"`` / ``"Q3FY2024"`` /
                     ``"H1FY2024"`` / ``"CY2023"``.
        source:      Raw substring matched in the input.
    """

    type: Literal["FY", "AY", "CY", "RANGE", "QUARTER", "UNKNOWN"]
    start_year: int | None
    end_year: int | None
    quarter: int | None
    canonical: str
    source: str


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _expand_2digit(yy: int) -> int:
    """Expand a 2-digit year. ``24`` → 2024, ``99`` → 1999.

    Cutoff is 70 (so ``70`` → 1970, ``69`` → 2069). This matches the
    convention used in :func:`kpi_engine.normalizer.parse_year` and is
    safe for Indian annual reports filed since 2000.
    """
    return 2000 + yy if yy <= 70 else 1900 + yy


def _fy_canonical(end_year: int) -> str:
    return f"FY{end_year}"


def _fy_bounds(end_year: int) -> tuple[int, int]:
    """Return ``(start_year, end_year)`` for an Indian fiscal year ending in
    March of ``end_year``."""
    return end_year - 1, end_year


# ─── Pattern table ───────────────────────────────────────────────────────────
# Order matters: longer / more-specific patterns first so a quarter is
# never swallowed by the bare ``FYxx`` matcher.

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # ---- Quarters ----------------------------------------------------------
    # "Q3 FY24", "Q3FY2024", "Q3 FY 2024", "Q3'24"
    ("QUARTER",
     re.compile(r"\bQ([1-4])\s*(?:FY)?\s*['’]?(\d{2,4})\b", re.IGNORECASE)),
    # "FY24 Q3", "FY 2024 Q3"
    ("QUARTER_TAIL",
     re.compile(r"\bFY\s*['’]?(\d{2,4})\s*Q([1-4])\b", re.IGNORECASE)),

    # ---- Half-year ranges --------------------------------------------------
    # "H1FY24", "H1 FY 2024", "H2FY24"
    ("RANGE_H",
     re.compile(r"\bH([12])\s*FY\s*['’]?(\d{2,4})\b", re.IGNORECASE)),
    # "9MFY24", "9M FY 2024"
    ("RANGE_NM",
     re.compile(r"\b(\d{1,2})\s*M\s*FY\s*['’]?(\d{2,4})\b", re.IGNORECASE)),

    # ---- Fiscal year, hyphenated --------------------------------------------
    # "FY 2022-23", "FY 2022-2023", "FY2022-23"
    ("FY_HYPHEN_LONG",
     re.compile(r"\bFY\s*(\d{4})\s*[-–]\s*(\d{2,4})\b", re.IGNORECASE)),
    # "2022-23", "2022-2023" (bare hyphenated — context-dependent FY)
    ("FY_BARE_HYPHEN",
     re.compile(r"(?<![A-Za-z])(\d{4})\s*[-–]\s*(\d{2,4})(?!\d)")),

    # ---- Assessment year ----------------------------------------------------
    ("AY",
     re.compile(r"\bAY\s*['’]?(\d{2,4})\b", re.IGNORECASE)),

    # ---- Period-end phrasing -----------------------------------------------
    # "March 31, 2024", "31st March 2024", "March 31 2024"
    ("FY_MARCH",
     re.compile(
         r"\b(?:as\s+(?:at|on)\s+)?(?:31(?:st)?\s+March|March\s+31)[,\s]+(\d{4})\b",
         re.IGNORECASE,
     )),
    # "fiscal year ended ... 2024" / "financial year 2023-24"
    ("FY_PHRASE",
     re.compile(
         r"\b(?:fiscal|financial)\s+year\s+(?:ended|ending|of)?\s*"
         r"(?:March\s+31[,\s]+)?(\d{4})\b",
         re.IGNORECASE,
     )),

    # ---- Bare FY ------------------------------------------------------------
    # "FY2024", "FY 2024"
    ("FY_LONG",
     re.compile(r"\bFY\s*(\d{4})\b", re.IGNORECASE)),
    # "FY24", "FY'24"
    ("FY_SHORT",
     re.compile(r"\bFY\s*['’]?(\d{2})\b", re.IGNORECASE)),

    # ---- Calendar year ------------------------------------------------------
    # "CY2023", "CY 2023", "calendar year 2023"
    ("CY",
     re.compile(r"\b(?:CY|calendar\s+year)\s*(\d{4})\b", re.IGNORECASE)),
]


def _build_period(kind: str, m: re.Match[str]) -> Period | None:
    """Convert a regex match into a :class:`Period`."""
    src = m.group(0)

    if kind == "QUARTER":
        q = int(m.group(1))
        yy = int(m.group(2))
        end_year = yy if yy >= 100 else _expand_2digit(yy)
        sy, ey = _fy_bounds(end_year)
        return Period(
            type="QUARTER",
            start_year=sy,
            end_year=ey,
            quarter=q,
            canonical=f"Q{q}{_fy_canonical(end_year)}",
            source=src,
        )

    if kind == "QUARTER_TAIL":
        yy = int(m.group(1))
        q = int(m.group(2))
        end_year = yy if yy >= 100 else _expand_2digit(yy)
        sy, ey = _fy_bounds(end_year)
        return Period(
            type="QUARTER",
            start_year=sy,
            end_year=ey,
            quarter=q,
            canonical=f"Q{q}{_fy_canonical(end_year)}",
            source=src,
        )

    if kind == "RANGE_H":
        h = int(m.group(1))
        yy = int(m.group(2))
        end_year = yy if yy >= 100 else _expand_2digit(yy)
        sy, ey = _fy_bounds(end_year)
        return Period(
            type="RANGE",
            start_year=sy,
            end_year=ey,
            quarter=None,
            canonical=f"H{h}{_fy_canonical(end_year)}",
            source=src,
        )

    if kind == "RANGE_NM":
        n = int(m.group(1))
        yy = int(m.group(2))
        if not 1 <= n <= 12:
            return None
        end_year = yy if yy >= 100 else _expand_2digit(yy)
        sy, ey = _fy_bounds(end_year)
        return Period(
            type="RANGE",
            start_year=sy,
            end_year=ey,
            quarter=None,
            canonical=f"{n}M{_fy_canonical(end_year)}",
            source=src,
        )

    if kind == "FY_HYPHEN_LONG":
        sy = int(m.group(1))
        ey_raw = m.group(2)
        ey = int(ey_raw) if len(ey_raw) == 4 else (sy // 100) * 100 + int(ey_raw)
        end_year = ey + 1 if ey == sy else ey  # "FY 2022-23" → ends 2023
        # Indian convention: FYNNNN = the year of the closing March, so
        # "FY 2022-23" → FY2023.
        return Period(
            type="FY",
            start_year=end_year - 1,
            end_year=end_year,
            quarter=None,
            canonical=_fy_canonical(end_year),
            source=src,
        )

    if kind == "FY_BARE_HYPHEN":
        sy = int(m.group(1))
        ey_raw = m.group(2)
        ey = int(ey_raw) if len(ey_raw) == 4 else (sy // 100) * 100 + int(ey_raw)
        # Reject implausible ranges (e.g. "1234-56" in arbitrary text).
        if not 1990 <= sy <= 2099:
            return None
        if ey < sy or ey > sy + 1:
            return None
        return Period(
            type="FY",
            start_year=sy,
            end_year=ey,
            quarter=None,
            canonical=_fy_canonical(ey),
            source=src,
        )

    if kind == "AY":
        yy = int(m.group(1))
        end_year = yy if yy >= 100 else _expand_2digit(yy)
        sy, ey = _fy_bounds(end_year)
        return Period(
            type="AY",
            start_year=sy,
            end_year=ey,
            quarter=None,
            canonical=f"AY{end_year}",
            source=src,
        )

    if kind == "FY_MARCH":
        end_year = int(m.group(1))
        return Period(
            type="FY",
            start_year=end_year - 1,
            end_year=end_year,
            quarter=None,
            canonical=_fy_canonical(end_year),
            source=src,
        )

    if kind == "FY_PHRASE":
        end_year = int(m.group(1))
        return Period(
            type="FY",
            start_year=end_year - 1,
            end_year=end_year,
            quarter=None,
            canonical=_fy_canonical(end_year),
            source=src,
        )

    if kind == "FY_LONG":
        end_year = int(m.group(1))
        return Period(
            type="FY",
            start_year=end_year - 1,
            end_year=end_year,
            quarter=None,
            canonical=_fy_canonical(end_year),
            source=src,
        )

    if kind == "FY_SHORT":
        yy = int(m.group(1))
        end_year = _expand_2digit(yy)
        return Period(
            type="FY",
            start_year=end_year - 1,
            end_year=end_year,
            quarter=None,
            canonical=_fy_canonical(end_year),
            source=src,
        )

    if kind == "CY":
        cy = int(m.group(1))
        return Period(
            type="CY",
            start_year=cy,
            end_year=cy,
            quarter=None,
            canonical=f"CY{cy}",
            source=src,
        )

    return None


# ─── Public API ──────────────────────────────────────────────────────────────


def parse_period(s: str, fiscal_year_end_month: int = 3) -> Period | None:
    """Return the first :class:`Period` found in ``s``, or ``None``.

    Args:
        s: Free-form text — a header, table caption, paragraph, or row label.
        fiscal_year_end_month: Reserved for future support of non-March
            fiscal years (e.g. some banks use December). Currently
            informational only; all FY mappings assume the Indian
            April-March convention.

    Returns:
        A :class:`Period` matching the *earliest* recognisable period in
        the string, or ``None`` if no pattern matches.
    """
    if not s:
        return None
    best: tuple[int, Period] | None = None
    for kind, pat in _PATTERNS:
        m = pat.search(s)
        if not m:
            continue
        period = _build_period(kind, m)
        if period is None:
            continue
        if best is None or m.start() < best[0]:
            best = (m.start(), period)
    return best[1] if best else None


def parse_periods(s: str, fiscal_year_end_month: int = 3) -> list[Period]:
    """Return every distinct :class:`Period` found in ``s``, in textual order.

    Duplicates (same canonical form, same source span) are collapsed.
    """
    if not s:
        return []
    seen: set[tuple[str, int, int]] = set()
    found: list[tuple[int, Period]] = []
    for kind, pat in _PATTERNS:
        for m in pat.finditer(s):
            period = _build_period(kind, m)
            if period is None:
                continue
            key = (period["canonical"], m.start(), m.end())
            if key in seen:
                continue
            seen.add(key)
            found.append((m.start(), period))
    found.sort(key=lambda x: x[0])
    return [p for _, p in found]
