"""
Structured-metadata extraction from PDF pages.

Many corporate PDFs (annual reports, regulatory filings) include short
factual fields — Scrip Code, CIN, GSTIN, ISIN, Email, Phone, etc. —
laid out in headers, two-column blocks, or back-cover pages. These are
nearly impossible to retrieve via tree-based or keyword search because:

  - The values are short (no surrounding context to score on)
  - They sit in layout blocks that flatten poorly into paragraph text
  - The user query is usually exact ("What is the CIN?") rather than topical

This module runs alongside the other per-page extractors and produces a
flat ``dict[str, str]`` of well-known fields. Two strategies:

  1. **Regex patterns** for fields with deterministic shapes
     (CIN: ``[LU]_____MH____PLC______``, GSTIN: 15 chars, etc.).
  2. **Label-aware scan** of ``<label>: <value>`` pairs in the raw text.

Output is stored on each page's ``metadata.fields`` dict and consumed by
``lib.metadata_lookup`` at query time.
"""

from __future__ import annotations

import re
from typing import Iterable


# ── Deterministic patterns ───────────────────────────────────────────────────
# Each pattern captures group 1 = the canonical value.

_REGEX_PATTERNS: list[tuple[str, str]] = [
    # Indian Corporate Identification Number — 21 chars
    # L/U + 5 digits + 2-letter state code + 4 digits + 3 letters + 6 digits
    ("CIN",          r"\b([LU]\d{5}[A-Z]{2}\d{4}[A-Z]{3}\d{6})\b"),

    # GSTIN — 15 chars: 2 digit state + 10 char PAN + 1 entity + 1 'Z' + 1 check
    ("GSTIN",        r"\b(\d{2}[A-Z]{5}\d{4}[A-Z][\dA-Z]Z[\dA-Z])\b"),

    # PAN — 10 chars: 5 letters + 4 digits + 1 letter
    ("PAN",          r"\b([A-Z]{5}\d{4}[A-Z])\b"),

    # ISIN — 12 chars, India ISINs start with INE / INF
    ("ISIN",         r"\b(IN[EFA0-9][\dA-Z]{9})\b"),

    # Scrip Code (BSE) — preceded by "Scrip Code"/"BSE Code" label
    ("Scrip Code",   r"(?:[Ss]crip\s+[Cc]ode|BSE\s+Code|BSE\s*Scrip\s*Code)\s*[:\-]?\s*(\d{6})"),

    # Scrip Symbol (NSE) — preceded by "Scrip Symbol"/"NSE Symbol" label
    ("Scrip Symbol", r"(?:[Ss]crip\s+[Ss]ymbol|NSE\s+Symbol|NSE\s*Code)\s*[:\-]?\s*([A-Z][A-Z0-9]{1,14})"),

    # Email — standard
    ("Email",        r"\b([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b"),

    # Website — http(s) or bare www.*
    ("Website",      r"\b((?:https?://|www\.)[A-Za-z0-9.\-]+\.[A-Za-z]{2,}(?:/\S*)?)\b"),

    # Indian phone — +91 optional, 10 digits with optional dash/space groupings
    ("Phone",        r"(\+?91[\s\-]?\d{10}\b|\b\d{4}[\s\-]?\d{6,7}\b|\b\d{3}[\s\-]?\d{3}[\s\-]?\d{4}\b)"),
]


# ── Label-anchored generic scan ───────────────────────────────────────────────
# Free-form ``Label: value`` pairs. The label-side list is conservative —
# only fields a user is likely to ask about.

_LABEL_FIELDS: list[tuple[str, list[str]]] = [
    ("Scrip Code",            ["scrip code", "bse code", "bse scrip code"]),
    ("Scrip Symbol",          ["scrip symbol", "nse symbol", "nse code", "ticker"]),
    ("CIN",                   ["cin", "corporate identification number"]),
    ("GSTIN",                 ["gstin", "gst number", "gst no", "goods and services tax"]),
    ("PAN",                   ["pan", "pan number", "permanent account number"]),
    ("TAN",                   ["tan", "tan number"]),
    ("ISIN",                  ["isin", "isin number", "isin code"]),
    ("Email",                 ["email", "e-mail", "email id", "email address"]),
    ("Phone",                 ["phone", "telephone", "tel", "contact number", "mobile"]),
    ("Fax",                   ["fax", "fax number"]),
    ("Website",               ["website", "web site", "url"]),
    ("Registered Office",     ["registered office", "regd. office", "regd office"]),
    ("Corporate Office",      ["corporate office", "head office"]),
    ("Date of Incorporation", ["date of incorporation", "incorporation date"]),
    ("Auditor",               ["statutory auditor", "auditors", "auditor"]),
    ("Registrar",             ["registrar", "registrar and transfer agent", "rta"]),
    ("Bankers",               ["bankers", "principal bankers", "bank"]),
    ("Chairman",              ["chairman", "chairperson"]),
    ("Managing Director",     ["managing director", "md", "ceo", "chief executive"]),
    ("Company Secretary",     ["company secretary", "compliance officer"]),
]


# Pre-compile the label-anchored regex once per label term.
_LABEL_PATTERNS: list[tuple[str, re.Pattern]] = [
    (
        canonical,
        re.compile(
            r"(?:^|\n|\b)\s*(?:" + "|".join(re.escape(t) for t in terms) + r")\s*[:\-—]\s*"
            r"([^\n;]{2,200})",
            re.IGNORECASE | re.MULTILINE,
        ),
    )
    for canonical, terms in _LABEL_FIELDS
]


# ── Cleaning helpers ─────────────────────────────────────────────────────────

def _clean_value(raw: str) -> str:
    """Trim whitespace and any trailing label-fragment / punctuation noise."""
    val = raw.strip().strip(",;.|").strip()
    # Strip dangling continuation labels like "GSTIN" stuck on the end.
    val = re.split(r"\s{2,}|\bCIN\b|\bGSTIN\b|\bPAN\b", val)[0].strip()
    return val


def _is_plausible(field: str, value: str) -> bool:
    """Reject obviously-wrong matches (e.g. an Email that's just '@' + spaces)."""
    if not value or len(value) < 2:
        return False
    if field == "Email" and "@" not in value:
        return False
    if field == "Website" and "." not in value:
        return False
    if field == "Phone" and sum(c.isdigit() for c in value) < 7:
        return False
    return True


# ── Public API ───────────────────────────────────────────────────────────────

def extract_metadata_fields(text: str) -> dict[str, str]:
    """Find well-known structured fields in ``text``.

    Args:
        text: Concatenated raw text of a single PDF page.

    Returns:
        ``{canonical_field_name: value}`` — earliest occurrence wins.
        Empty dict if nothing was found.
    """
    if not text or not text.strip():
        return {}

    found: dict[str, str] = {}

    # ── Strategy 1 — deterministic shape-based regex ──
    for field, pattern in _REGEX_PATTERNS:
        if field in found:
            continue
        m = re.search(pattern, text)
        if m:
            value = _clean_value(m.group(1))
            if _is_plausible(field, value):
                found[field] = value

    # ── Strategy 2 — label-anchored Free-form scan ──
    for field, pattern in _LABEL_PATTERNS:
        if field in found:
            continue
        m = pattern.search(text)
        if m:
            value = _clean_value(m.group(1))
            if _is_plausible(field, value):
                found[field] = value

    return found


def _block_text(blk) -> str:
    """Get the text payload from either a LayoutBlock object or a plain dict."""
    if hasattr(blk, "text"):
        return getattr(blk, "text", "") or ""
    if isinstance(blk, dict):
        return blk.get("text") or ""
    return ""


def extract_metadata_from_blocks(blocks: Iterable) -> dict[str, str]:
    """Run extraction over PyMuPDF layout blocks (preserves layout boundaries).

    Each block typically holds a small coherent text unit (a column header,
    a footer line, etc.) — running per-block and merging gives better results
    on heavily-laid-out title pages than scanning the flattened raw_text.

    Args:
        blocks: Iterable of layout blocks (LayoutBlock objects OR plain dicts).

    Returns:
        Merged ``{field: value}`` dict; later blocks don't overwrite earlier hits.
    """
    merged: dict[str, str] = {}
    if not blocks:
        return merged
    for blk in blocks:
        text = _block_text(blk).strip()
        if not text:
            continue
        for k, v in extract_metadata_fields(text).items():
            merged.setdefault(k, v)
    return merged
