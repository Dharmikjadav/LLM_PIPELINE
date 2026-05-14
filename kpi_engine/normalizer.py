"""Number / unit / currency parsing.

Turns strings the way they appear in Indian and global annual reports
into ``(value, unit, currency)`` triples:

    "₹120 crore"           → (1_200_000_000.0, "inr",     "INR")
    "Rs. 1,234.5 lakh"     → (123_450_000.0,   "inr",     "INR")
    "23.4%"                → (23.4,            "percent", None)
    "$1.2B"                → (1_200_000_000.0, "usd",     "USD")
    "USD 500 million"      → (500_000_000.0,   "usd",     "USD")
    "(`120.5)"             → (-120.5,          "inr",     "INR")
    "NIL" / "—"            → (0.0,             "ratio",   None)

When parsing fails, returns ``(None, "raw", None)`` and the row will fall
back to its raw string for display while skipping numeric reasoning.
"""

from __future__ import annotations

import re

# ── Indian-numbering aware multipliers ───────────────────────────────────────
_MULTIPLIERS: dict[str, float] = {
    "":        1.0,
    "k":       1e3,
    "thousand": 1e3,
    "lakh":    1e5,
    "lakhs":   1e5,
    "lac":     1e5,
    "lacs":    1e5,
    "mn":      1e6,
    "million": 1e6,
    "millions": 1e6,
    "cr":      1e7,
    "crore":   1e7,
    "crores":  1e7,
    "bn":      1e9,
    "billion": 1e9,
    "billions": 1e9,
    "tn":      1e12,
    "trillion": 1e12,
}

# ── Currency tokens ──────────────────────────────────────────────────────────
# Map raw token → (currency_code, unit_label). The Rupee back-tick (`) and
# the literal ₹ both appear in scanned Indian annual reports.
_CURRENCY_TOKENS: dict[str, tuple[str, str]] = {
    "₹":   ("INR", "inr"),
    "rs":  ("INR", "inr"),
    "rs.": ("INR", "inr"),
    "inr": ("INR", "inr"),
    "`":   ("INR", "inr"),     # PDF-rendered rupee sign
    "$":   ("USD", "usd"),
    "us$": ("USD", "usd"),
    "usd": ("USD", "usd"),
    "€":   ("EUR", "eur"),
    "eur": ("EUR", "eur"),
    "£":   ("GBP", "gbp"),
    "gbp": ("GBP", "gbp"),
    "¥":   ("JPY", "jpy"),
    "jpy": ("JPY", "jpy"),
}

# Strings that legitimately mean "zero" or "no value reported".
_NIL_TOKENS = {"-", "—", "–", "nil", "n/a", "na", "—"}


_NUMBER_RE = re.compile(
    r"""
    (?P<sign>[\(\-])?                         # optional sign or paren-wrapper
    \s*
    (?P<currency>₹|`|Rs\.?|INR|US\$|\$|USD|€|EUR|£|GBP|¥|JPY)?
    \s*
    (?P<num>\d+(?:,\d{2,3})*(?:\.\d+)?)        # 1,234,567.89 / 1,23,456.78 / 18161
    \s*
    (?P<mult>k|thousand|lakh[s]?|lacs?|mn|million[s]?|cr|crore[s]?|bn|billion[s]?|tn|trillion)?
    \s*
    (?P<pct>%)?
    \s*
    (?P<close_paren>\))?
    """,
    re.IGNORECASE | re.VERBOSE,
)


def parse_value(s: str | None) -> tuple[float | None, str, str | None]:
    """Parse one cell / span into ``(value, unit, currency)``.

    Tolerant of surrounding whitespace, line breaks, and stray characters.
    Returns ``(None, "raw", None)`` if no number is found.
    """
    if s is None:
        return None, "raw", None
    raw = str(s).strip()
    if not raw:
        return None, "raw", None
    low = raw.lower()
    if low in _NIL_TOKENS or low.replace(".", "") in _NIL_TOKENS:
        return 0.0, "ratio", None

    m = _NUMBER_RE.search(raw)
    if not m:
        return None, "raw", None

    # ── Numeric core ──
    digits = m.group("num").replace(",", "")
    try:
        val = float(digits)
    except ValueError:
        return None, "raw", None

    # ── Sign (parens or leading -) ──
    if m.group("sign") in ("-", "(") or m.group("close_paren") == ")":
        val = -val

    # ── Multiplier ──
    mult_tok = (m.group("mult") or "").lower()
    val *= _MULTIPLIERS.get(mult_tok, 1.0)

    # ── Percent or currency ──
    if m.group("pct"):
        return val, "percent", None

    cur_tok = (m.group("currency") or "").lower().rstrip(".")
    if cur_tok in _CURRENCY_TOKENS:
        currency, unit = _CURRENCY_TOKENS[cur_tok]
        return val, unit, currency

    # No currency detected — emit a unit hint based on magnitude (helps
    # downstream code avoid treating "157" as INR by default).
    return val, "number", None


# ── Year detection ────────────────────────────────────────────────────────────
# Patterns we'll meet in Indian annual reports.

_YEAR_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bFY\s*(\d{4})\b", re.IGNORECASE),       # FY2024 / FY 2024
    re.compile(r"\bFY\s*['’]?(\d{2})\b", re.IGNORECASE),  # FY24 / FY'24
    re.compile(r"\b(?:fiscal|financial)\s+year\s+(?:ended|ending|of)?\s*"
               r"(?:March\s+31[,\s]+)?(\d{4})\b", re.IGNORECASE),
    re.compile(r"\b(?:as\s+at\s+|as\s+on\s+)?(?:March\s+31[,\s]+)(\d{4})\b", re.IGNORECASE),
    re.compile(r"\b(\d{4})\s*[-–]\s*(\d{2,4})\b"),         # 2023-24 / 2023–2024
    re.compile(r"\b(20\d{2})\b"),                          # bare year
]


def parse_year(s: str | None) -> str | None:
    """Best-effort year extraction from a header / row label / context blob.

    Returns the canonical 4-digit year string, or ``None`` if nothing found.
    For 2-digit ``FY24`` style hits, expands to ``2024``.
    """
    if not s:
        return None
    for pat in _YEAR_PATTERNS:
        m = pat.search(s)
        if not m:
            continue
        y = m.group(1)
        if len(y) == 2:
            # FY24 → 2024; FY99 → 1999 (cutoff at 2070, arbitrary but safe).
            yi = int(y)
            return f"20{y}" if yi <= 70 else f"19{y}"
        return y
    return None


# ── Quarter detection ────────────────────────────────────────────────────────

_QUARTER_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bQ([1-4])\s*(?:FY|F)?\s*['’]?\d{2,4}\b", re.IGNORECASE),  # Q3FY24, Q3 FY 2024, Q3'24
    re.compile(r"\b(?:FY|F)\s*['’]?\d{2,4}\s*Q([1-4])\b", re.IGNORECASE),   # FY24 Q3
    re.compile(r"\bquarter\s+([1-4])\s+of\b", re.IGNORECASE),               # Quarter 3 of FY...
    re.compile(r"\b([1-4])(?:st|nd|rd|th)?\s+quarter\b", re.IGNORECASE),    # 3rd quarter
]


def parse_quarter(s: str | None) -> int | None:
    """Return the quarter integer (1-4) if the string mentions a quarter.

    Returns None for annual / undisclosed periods. Used alongside
    ``parse_year`` so (year, quarter) form a unique time bucket and Q3
    EPS doesn't collide with Q4 EPS in the dedupe key.
    """
    if not s:
        return None
    for pat in _QUARTER_PATTERNS:
        m = pat.search(s)
        if m:
            try:
                q = int(m.group(1))
                if 1 <= q <= 4:
                    return q
            except (TypeError, ValueError):
                pass
    return None


# ── Consolidated / standalone detection ──────────────────────────────────────

_CONSOLIDATED_RE = re.compile(
    r"\bconsolidat(?:ed|ion)\b|\bgroup\s+(?:results|financials)\b",
    re.IGNORECASE,
)
_STANDALONE_RE = re.compile(
    r"\bstandalone\b|\bunconsolidat(?:ed|ion)\b|\bparent\s+only\b",
    re.IGNORECASE,
)


def parse_consolidation(*chunks: str | None) -> bool | None:
    """Return True for consolidated, False for standalone, None for unknown.

    Pass any number of context strings (row label, table title, section
    name, table caption); the FIRST string with a clear signal wins.
    Prose ambiguity (both terms present) → None, since rows like
    "consolidated and standalone" appear in comparison tables and we'd
    rather not commit either way.
    """
    for chunk in chunks:
        if not chunk:
            continue
        has_cons = bool(_CONSOLIDATED_RE.search(chunk))
        has_std  = bool(_STANDALONE_RE.search(chunk))
        if has_cons and not has_std:
            return True
        if has_std and not has_cons:
            return False
        # both or neither: keep looking in the next chunk
    return None
