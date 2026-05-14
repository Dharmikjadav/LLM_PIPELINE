"""
Direct metadata lookup — answers short factual queries without LLM calls.

Workflow at query time
──────────────────────
1. Glob ``output/json/page_NNN.json`` and read each ``metadata.fields`` dict.
2. Match the query against known field names (CIN, Scrip Code, GSTIN, …) via
   a small alias table — "what is the cin number?" maps to the ``CIN`` field.
3. Return the first non-empty value found, with the page number for citation.

This is ~99% accurate for these queries because the values are *deterministic*
(regex-extracted at parse time), not retrieved via similarity.

The function returns a structured result so ``query.py`` can build a QAResponse
that bypasses tree-search and the LLM entirely when the lookup succeeds.
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Iterable


# Map free-form user phrasing → canonical field name from the extractor.
# All keys must be lower-case; matching is substring.
_FIELD_ALIASES: dict[str, list[str]] = {
    "Scrip Code":            ["scrip code", "bse code", "bse scrip"],
    "Scrip Symbol":          ["scrip symbol", "nse symbol", "ticker", "stock symbol"],
    "CIN":                   ["cin", "corporate identification", "corporate identity"],
    "GSTIN":                 ["gstin", "gst number", "gst no", "gst registration"],
    "PAN":                   ["pan number", "pan no", "permanent account"],
    "TAN":                   ["tan number", "tan no"],
    "ISIN":                  ["isin"],
    "Email":                 ["email", "e-mail", "email address", "email id"],
    "Phone":                 ["phone", "telephone", "contact number", "tel number"],
    "Fax":                   ["fax", "fax number"],
    "Website":               ["website", "web site", "url", "homepage"],
    "Registered Office":     ["registered office", "regd. office", "regd office"],
    "Corporate Office":      ["corporate office", "head office"],
    "Date of Incorporation": ["date of incorporation", "incorporation date"],
    "Auditor":               ["auditor", "auditors", "statutory auditor"],
    "Registrar":             ["registrar", "rta", "transfer agent"],
    "Bankers":               ["banker", "bankers"],
    "Chairman":              ["chairman", "chairperson"],
    "Managing Director":     ["managing director", "ceo", "chief executive"],
    "Company Secretary":     ["company secretary", "compliance officer"],
}


# Trigger words: queries containing these are *probably* factual lookups.
_TRIGGER_KEYWORDS = (
    "what is the", "what's the", "give me the", "give me",
    "tell me the", "show me the", "find the",
    "what is", "whats", "what's",
    "code", "number", "id ", "symbol",
    "email", "phone", "website", "address",
    "cin", "gstin", "pan", "isin", "tan", "scrip",
)


# ── Result type ──────────────────────────────────────────────────────────────

class MetadataHit(dict):
    """Lightweight result of a successful metadata lookup.

    Behaves like a dict so callers can ``json.dumps(...)`` it directly, but
    also exposes attributes for ergonomic access in ``query.py``.
    """

    @property
    def field(self) -> str:        return self["field"]
    @property
    def value(self) -> str:        return self["value"]
    @property
    def page_number(self) -> int:  return self["page_number"]
    @property
    def confidence(self) -> float: return self["confidence"]


# ── Public API ───────────────────────────────────────────────────────────────

def looks_like_metadata_query(query: str) -> bool:
    """Cheap filter: does this query smell like a short factual lookup?"""
    if not query:
        return False
    q = query.lower().strip()
    # Very long queries are unlikely to be a metadata lookup.
    if len(q) > 100:
        return False
    return any(kw in q for kw in _TRIGGER_KEYWORDS)


def _resolve_field(query: str) -> str | None:
    """Find which canonical field the query is asking about, if any."""
    q = query.lower()
    for canonical, aliases in _FIELD_ALIASES.items():
        for alias in aliases:
            if alias in q:
                return canonical
    return None


def _iter_page_metadata(pages_dir: str) -> Iterable[tuple[int, dict[str, str]]]:
    """Yield ``(page_number, fields_dict)`` for every parsed page that has fields."""
    json_dir = os.path.join(pages_dir.rstrip("/"), "json")
    paths = sorted(glob.glob(os.path.join(json_dir, "page_*.json")))
    if not paths:
        # Fallback: try all_pages.json
        combined = os.path.join(json_dir, "all_pages.json")
        if not os.path.exists(combined):
            return
        try:
            with open(combined, encoding="utf-8") as f:
                data = json.load(f)
            for page in data.get("pages", data if isinstance(data, list) else []):
                fields = (page.get("metadata") or {}).get("fields") or {}
                if fields:
                    yield int(page.get("page_number", 0)), fields
        except Exception:
            return
        return

    for path in paths:
        try:
            with open(path, encoding="utf-8") as f:
                page = json.load(f)
        except Exception:
            continue
        fields = (page.get("metadata") or {}).get("fields") or {}
        if fields:
            yield int(page.get("page_number", 0)), fields


def lookup(query: str, pages_dir: str = "output") -> MetadataHit | None:
    """Try to answer ``query`` directly from extracted metadata fields.

    Args:
        query:     User's natural-language query.
        pages_dir: pdf_parser output dir (containing ``json/page_*.json``).

    Returns:
        ``MetadataHit`` if a field is identified AND a value exists in the
        document, else ``None`` (caller should fall through to tree search).
    """
    if not looks_like_metadata_query(query):
        return None

    field = _resolve_field(query)
    if field is None:
        return None

    # First-occurrence wins — usually it's on page 1 / back cover.
    for page_num, fields in _iter_page_metadata(pages_dir):
        value = fields.get(field)
        if value:
            return MetadataHit({
                "field":       field,
                "value":       str(value).strip(),
                "page_number": page_num,
                "confidence":  0.95,
            })

    return None


def lookup_in_corpus(query: str, corpus_dir: str) -> tuple["MetadataHit | None", str | None]:
    """Multi-doc variant of ``lookup``: scans every document in the corpus.

    Returns ``(hit, doc_id)`` — both ``None`` when no field is identified or
    no document has that field. ``doc_id`` is included so callers can build
    multi-doc citations like ``[sun_pharma_2021 / Page 1]``.
    """
    if not looks_like_metadata_query(query):
        return None, None

    field = _resolve_field(query)
    if field is None:
        return None, None

    # Lazy import — keeps lib/metadata_lookup.py free of corpus dependency in
    # single-doc callers that don't pass corpus_dir.
    from lib.corpus import load_corpus  # noqa: PLC0415

    corpus = load_corpus(corpus_dir)
    for doc in corpus.documents:
        # 1. Try the doc-level aggregated_fields first (cheap, in-memory).
        agg = (doc.metadata or {}).get("aggregated_fields") or {}
        value = agg.get(field)
        if value:
            return MetadataHit({
                "field":       field,
                "value":       str(value).strip(),
                "page_number": 1,           # aggregated → unknown page
                "confidence":  0.90,
            }), doc.doc_id

        # 2. Fall through to per-page scan (gives precise page citation).
        hit = lookup(query, pages_dir=doc.paths.pages_dir)
        if hit is not None:
            return hit, doc.doc_id

    return None, None


def list_all_fields(pages_dir: str = "output") -> dict[str, list[tuple[int, str]]]:
    """Diagnostic: every field found across the document.

    Returns a dict like ``{"CIN": [(1, "L24...."), ...]}``. Useful for
    ``tree_inspect.py`` style debugging.
    """
    by_field: dict[str, list[tuple[int, str]]] = {}
    for page_num, fields in _iter_page_metadata(pages_dir):
        for k, v in fields.items():
            by_field.setdefault(k, []).append((page_num, v))
    return by_field
