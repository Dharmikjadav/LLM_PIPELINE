"""Rule-based validator that catches the largest hallucination class.

After ``parse_answer()`` produces a :class:`QAResponse` we run three
deterministic gates against the actual evidence block that was sent to
the LLM. The validator never rejects an answer outright — it attaches
``validation_warnings`` to ``response.metadata`` and **hard-caps
confidence at** :data:`HALLUCINATION_CONFIDENCE_CAP` so callers (or
the user reading the CLI output) can see something is off.

Why post-hoc, not in-prompt
───────────────────────────
The system prompt already forbids guessing, but local 3B–14B models
slip occasionally — they cite a page that wasn't retrieved, or quote
a number that isn't in the evidence. Prompts are advice; this is a
gate.

Three gates
───────────
1. **Cited-page membership** — every page in ``response.sources`` must
   appear in ``evidence_pages`` (the set of pages the assembler
   actually packed into the prompt). Catches "Page 99" citations on a
   query that only saw pages 10–20.

2. **Number support** — every digit-token in the answer (``[\\d,]+``
   plus optional ``.\\d+`` and trailing ``%``) must occur in the
   evidence block within a small numeric tolerance. Catches "Revenue
   ₹500M" when the evidence block actually says "Revenue ₹600M".

3. **Schedule-title support** — phrases matching ``NOTE \\w+`` /
   ``Schedule \\w+`` / ``Annexure \\w+`` (common in Indian financial
   PDFs) must be present in the evidence. Catches "as per NOTE 3A(II)"
   when only NOTE 3A(I) was retrieved.

Each gate is independent — a failing gate adds a warning string but
does not block the others. Confidence is capped *once* at the end if
any gate failed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from qa_engine.models.qa_response import QAResponse


# Hard cap applied to ``QAResponse.confidence`` when any gate fails.
# 0.4 is below the typical "use the answer" threshold a caller would set
# but high enough that the warning is informational rather than alarming.
HALLUCINATION_CONFIDENCE_CAP = 0.40

# Number-token regex: integer or decimal, with optional thousands separators
# and an optional trailing percent. Captured as a single token.
_NUMBER_RE = re.compile(r"-?\d{1,3}(?:[,\s]\d{3})*(?:\.\d+)?%?|-?\d+(?:\.\d+)?%?")

# Patterns matching page citations / metadata that should be STRIPPED from
# the answer before number-extraction. Otherwise "(Page 5)" causes "5"
# to be flagged as an unsupported number even though it's a citation,
# not a claim about evidence content.
_CITATION_RE = re.compile(
    r"\(?\s*(?:page|pg|p\.?|pages|pp\.?)\s*\.?\s*[0-9,\s\-and]+\)?",
    re.IGNORECASE,
)
# Also strip year tokens like FY23, FY2023, Q1 FY24 — these are date
# references, not numeric claims that need evidence support.
_YEAR_TOKEN_RE = re.compile(
    r"\b(?:FY|fy|H[12]|Q[1-4])\s*\d{1,4}\b",
    re.IGNORECASE,
)

# Schedule / note / annexure references commonly found in Indian financial
# PDFs. ``\w+`` here covers things like ``3A(I)``, ``17.5``, ``B``.
_SCHEDULE_RE = re.compile(
    r"\b(?:note|schedule|annexure|exhibit)\s*[:\-]?\s*([0-9A-Z][\w()./-]*)\b",
    re.IGNORECASE,
)

# How close two numbers must be (relative) to count as a match. 0.5%
# tolerates rounding ("4,425.5" vs "4425.49"); anything bigger is
# treated as a different number.
_NUMERIC_TOLERANCE = 0.005


@dataclass
class ValidationResult:
    """Outcome of validation."""

    ok: bool = True
    warnings: list[str] = field(default_factory=list)


def validate_answer(
    response: QAResponse,
    evidence_pages: set[int],
    evidence_text: str,
) -> ValidationResult:
    """Run the three gates and mutate ``response`` in place.

    On any failure:
      * a short string is appended to ``response.metadata['validation_warnings']``
      * ``response.confidence`` is capped at :data:`HALLUCINATION_CONFIDENCE_CAP`

    Returns a :class:`ValidationResult` so callers can react programmatically
    (e.g. surface a "low-confidence answer" banner in the CLI).
    """
    result = ValidationResult()
    if response.not_found:
        # Not-found is its own thing — the LLM honestly declined; no need
        # to also flag the lack of citations.
        return result

    answer_text = response.answer or ""
    evid_norm = (evidence_text or "")

    # ── Gate 1: cited-page membership ────────────────────────────────────────
    if response.sources:
        rogue = [s.page for s in response.sources
                 if s.page and s.page not in evidence_pages]
        if rogue:
            result.warnings.append(
                f"cited pages not in evidence set: {sorted(set(rogue))}"
            )

    # ── Gate 2: every number in the answer must be in evidence ──────────────
    # Strip page citations and year tokens before extracting numbers — those
    # are metadata, not claims that need evidence support.
    answer_for_numbers = _CITATION_RE.sub(" ", answer_text)
    answer_for_numbers = _YEAR_TOKEN_RE.sub(" ", answer_for_numbers)
    answer_numbers = _extract_numbers(answer_for_numbers)
    if answer_numbers:
        evid_numbers = _extract_numbers(evid_norm)
        unsupported = _unsupported_numbers(answer_numbers, evid_numbers)
        if unsupported:
            preview = ", ".join(unsupported[:5])
            more = "" if len(unsupported) <= 5 else f" (+{len(unsupported)-5} more)"
            result.warnings.append(
                f"numbers in answer not found in evidence: {preview}{more}"
            )

    # ── Gate 3: schedule / note references must be present ──────────────────
    answer_schedules = {m.group(0).lower() for m in _SCHEDULE_RE.finditer(answer_text)}
    if answer_schedules:
        evid_lower = evid_norm.lower()
        missing = sorted(s for s in answer_schedules if s.lower() not in evid_lower)
        if missing:
            result.warnings.append(
                f"schedule/note references not in evidence: {missing[:3]}"
            )

    # ── Apply on failure ─────────────────────────────────────────────────────
    if result.warnings:
        result.ok = False
        meta = response.metadata if isinstance(response.metadata, dict) else {}
        meta = dict(meta)
        existing = list(meta.get("validation_warnings", []))
        existing.extend(result.warnings)
        meta["validation_warnings"] = existing
        response.metadata = meta
        if response.confidence > HALLUCINATION_CONFIDENCE_CAP:
            response.confidence = HALLUCINATION_CONFIDENCE_CAP

    return result


# ── Helpers ──────────────────────────────────────────────────────────────────


def _extract_numbers(text: str) -> list[float]:
    """Extract every parseable numeric token from ``text``."""
    nums: list[float] = []
    for m in _NUMBER_RE.finditer(text or ""):
        token = m.group(0)
        try:
            cleaned = token.replace(",", "").replace(" ", "").rstrip("%")
            nums.append(float(cleaned))
        except ValueError:
            continue
    return nums


def _unsupported_numbers(
    answer_nums: list[float],
    evid_nums: list[float],
) -> list[str]:
    """Return the answer numbers absent from evidence (within tolerance)."""
    if not answer_nums:
        return []
    if not evid_nums:
        return [_fmt(n) for n in answer_nums]

    out: list[str] = []
    for a in answer_nums:
        if not _has_close_match(a, evid_nums):
            out.append(_fmt(a))
    return out


def _has_close_match(target: float, candidates: list[float]) -> bool:
    """True when any candidate is within :data:`_NUMERIC_TOLERANCE` of target."""
    abs_target = abs(target)
    for c in candidates:
        if c == target:
            return True
        if abs_target == 0:
            if abs(c) < 0.001:
                return True
        else:
            if abs(c - target) / abs_target <= _NUMERIC_TOLERANCE:
                return True
    return False


def _fmt(n: float) -> str:
    """Pretty-print a float without a trailing .0 for whole numbers."""
    if n == int(n):
        return str(int(n))
    return f"{n:.4g}"
