"""Quote verifier for sector-aware KPI extraction.

Single discipline
─────────────────
Every :class:`kpi_engine.models.kpi.KPIRow` produced by the rule layer
or the LLM fallback must carry an ``exact_quote`` that is a verbatim
substring of the source page text. The Step 12 acceptance criterion is
**100 % of returned rows have a verified ``exact_quote``** — that is
what this module enforces.

Two normalisations
──────────────────
Real PDFs introduce two cosmetic differences between the source page
text and an LLM-emitted quote that we must tolerate WITHOUT loosening
the verbatim discipline:

* **Whitespace.** PDF text often contains odd runs of spaces or
  newlines that get folded by the QA prompt or the LLM's reformatting.
  We collapse every whitespace run to a single space on BOTH sides
  before substring testing.
* **Casing.** The LLM occasionally returns quotes with normalised
  casing (``r&d`` vs ``R&D``). We compare case-insensitively.

We do NOT strip punctuation or diacritics — those are content. A row
whose quote drops a trailing comma or a rupee glyph is a real
mismatch and must be flagged.

API
───
* :func:`normalize_for_match`  — apply the two normalisations.
* :func:`verify_quote`         — bool predicate. Returns True iff
                                 ``exact_quote`` is a contiguous
                                 substring of the source after
                                 normalisation.
* :func:`verify_row`           — verify a :class:`KPIRow` against the
                                 page text it cites; populate
                                 ``warnings`` and ``review_status`` in
                                 place. Returns True / False.
"""

from __future__ import annotations

import re
from typing import Iterable

from kpi_engine.models.kpi import KPIRow

_WS_RE = re.compile(r"\s+")


def normalize_for_match(s: str) -> str:
    """Lower-case and collapse every whitespace run to a single space.

    Empty / ``None`` input returns ``""``.
    """
    if not s:
        return ""
    return _WS_RE.sub(" ", s.lower()).strip()


def verify_quote(exact_quote: str, source_page_text: str) -> bool:
    """Return True iff ``exact_quote`` is a verbatim substring of
    ``source_page_text`` after the two normalisations.

    Empty quotes always fail — a row without a citation cannot be
    promoted, regardless of what the value claims.
    """
    if not exact_quote or not source_page_text:
        return False
    needle = normalize_for_match(exact_quote)
    haystack = normalize_for_match(source_page_text)
    if not needle or not haystack:
        return False
    return needle in haystack


def verify_row(row: KPIRow, source_page_text: str) -> bool:
    """Verify one :class:`KPIRow` against its source page text.

    Mutations
    ─────────
    * Adds ``"unverified_quote"`` (or ``"empty_quote"``) to ``row.warnings``
      when the quote fails to match.
    * Sets ``row.review_status = "rejected"`` on failure (so Step 9's
      promotion gate skips it).
    * Leaves the row unchanged on success — the row stays
      ``review_status="pending"`` until Step 9 promotes it.

    Returns the same boolean as :func:`verify_quote` for ergonomic
    inline use.
    """
    if not row.exact_quote:
        if "empty_quote" not in row.warnings:
            row.warnings.append("empty_quote")
        row.review_status = "rejected"
        return False
    if not verify_quote(row.exact_quote, source_page_text):
        if "unverified_quote" not in row.warnings:
            row.warnings.append("unverified_quote")
        row.review_status = "rejected"
        return False
    return True


def verify_rows(
    rows: Iterable[KPIRow],
    *,
    page_texts: dict[int, str],
) -> tuple[list[KPIRow], list[KPIRow]]:
    """Bulk-verify rows; split into ``(verified, rejected)``.

    Args:
        rows:        Any iterable of :class:`KPIRow`.
        page_texts:  ``{page_number: page_text}`` lookup. Rows whose
                     ``page`` is not in this map are rejected with
                     ``"missing_source_page"``.

    Returns:
        ``(verified_rows, rejected_rows)``. The split is non-destructive —
        the same row objects are mutated in place; the rejected list
        contains rows whose ``review_status`` has been set to
        ``"rejected"``.
    """
    ok: list[KPIRow] = []
    bad: list[KPIRow] = []
    for row in rows:
        src = page_texts.get(int(row.page))
        if src is None:
            if "missing_source_page" not in row.warnings:
                row.warnings.append("missing_source_page")
            row.review_status = "rejected"
            bad.append(row)
            continue
        if verify_row(row, src):
            ok.append(row)
        else:
            bad.append(row)
    return ok, bad
