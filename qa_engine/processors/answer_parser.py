"""
Parse raw LLM responses into structured QAResponse objects.

Two output modes:
- "text"  — raw answer string; citations extracted via regex
- "json"  — LLM returns a JSON object; parsed and validated
- "auto"  — try JSON first, fall back to text

Confidence scoring
──────────────────
Final confidence = retrieval_confidence × answer_quality_score

answer_quality_score:
  1.00 — answer contains numeric data AND a page citation
  0.70 — answer found, substantive, but no explicit citation
  0.30 — answer is NOT_FOUND_PHRASE
  0.00 — answer is empty
"""

from __future__ import annotations

import json
import re
import time
import warnings
from typing import Any

from qa_engine import config
from qa_engine.models.qa_response import QAResponse, SourceReference
from qa_engine.processors.citation_builder import build_sources, inject_missing_citations

# Regex to strip markdown fences.
_FENCE_RE = re.compile(r"```(?:json)?\s*", re.IGNORECASE)
_JSON_OBJECT_RE = re.compile(r"\{[\s\S]*\}", re.DOTALL)

# Quality regex — answer contains a number AND a page citation. The
# previous regex required ``<number> ... <citation>`` IN ORDER, so a
# citations-first answer like ``Page 42: Revenue was $500M`` failed to
# match and was scored 0.7 instead of 1.0. Two patterns now cover both
# orders; either one matching qualifies as "well-cited numeric".
_NUMBER_FRAGMENT = (
    r"\d[\d,\.]*\s*(?:%|percent|million|billion|crore|lakh|cr|mn|bn)?"
)
_CITE_FRAGMENT = r"(?:page\s+\d+|\(\s*p\.?\s*\d+\s*\)|\[\s*p\.?\s*\d+\s*\]|p\.\s*\d+)"
_NUMERIC_WITH_CITE_RE = re.compile(
    rf"{_NUMBER_FRAGMENT}.*?{_CITE_FRAGMENT}|{_CITE_FRAGMENT}.*?{_NUMBER_FRAGMENT}",
    re.IGNORECASE | re.DOTALL,
)

# NOT_FOUND detection — the LLM doesn't always echo the canonical sentinel
# verbatim. A small model on phi3 / qwen2.5:3b will write things like
# "the information is not found in the document", "no such data was
# found in the provided text", "this is not present in the document".
# A literal ``in answer.lower()`` substring check missed all of those
# and scored them 0.7 (substantive answer), inflating confidence on
# what was really a refusal.
_NOT_FOUND_PATTERNS = [
    re.compile(r"\bnot\s+found\s+in\s+(?:the\s+)?(?:document|text|provided\s+\w+)", re.IGNORECASE),
    re.compile(r"\bno\s+(?:such\s+)?(?:data|information|details?|answer)\s+(?:was\s+)?(?:found|available|present|provided)", re.IGNORECASE),
    re.compile(r"\binformation\s+(?:is\s+)?not\s+(?:available|present|provided|found)", re.IGNORECASE),
    re.compile(r"\b(?:cannot|can(?:'|’)?t|unable\s+to)\s+(?:find|locate|determine|answer)", re.IGNORECASE),
    re.compile(r"\bnot\s+(?:mentioned|stated|specified|provided|present)\s+in\s+the\s+(?:document|text|context)", re.IGNORECASE),
    re.compile(r"\bdocument\s+does\s+not\s+(?:contain|include|mention|provide)", re.IGNORECASE),
]


def _looks_not_found(answer: str) -> bool:
    """Detect refusal-style answers beyond the literal NOT_FOUND_PHRASE."""
    if not answer:
        return False
    if config.NOT_FOUND_PHRASE.lower() in answer.lower():
        return True
    return any(p.search(answer) for p in _NOT_FOUND_PATTERNS)


def score_answer_quality(answer: str) -> float:
    """Score how substantive and grounded the answer is (0.0–1.0)."""
    if not answer.strip():
        return 0.0
    if _looks_not_found(answer):
        return 0.3
    if _NUMERIC_WITH_CITE_RE.search(answer):
        return 1.0
    return 0.7


def _parse_json_from_text(raw: str) -> dict[str, Any] | None:
    """Try to extract and parse a JSON object from raw text."""
    cleaned = _FENCE_RE.sub("", raw).strip().rstrip("`").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    m = _JSON_OBJECT_RE.search(cleaned)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return None


def _validate_json_response(parsed: dict[str, Any]) -> dict[str, Any]:
    """Normalise a parsed JSON response to expected fields."""
    answer      = str(parsed.get("answer", "")).strip()
    answer_type = str(parsed.get("answer_type", "text_explanation")).strip()
    confidence  = float(parsed.get("confidence", 0.0))
    confidence  = max(0.0, min(1.0, confidence))

    raw_sources = parsed.get("sources", [])
    sources: list[SourceReference] = []
    if isinstance(raw_sources, list):
        for s in raw_sources:
            if isinstance(s, dict):
                try:
                    sources.append(SourceReference(
                        page=int(s.get("page", 0)),
                        section=str(s.get("section", "")),
                        element=str(s.get("element", "")),
                    ))
                except (TypeError, ValueError):
                    pass

    return {
        "answer":      answer,
        "answer_type": answer_type,
        "confidence":  confidence,
        "sources":     sources,
    }


def parse_answer(
    raw_text: str,
    output_mode: str,
    evidence_used: list[dict[str, Any]],
    intent: dict[str, Any] | None,
    search_confidence: float,
    model_name: str,
    start_time: float | None = None,
) -> QAResponse:
    """Convert a raw LLM response into a structured QAResponse.

    Args:
        raw_text:           Full response string from the model.
        output_mode:        "text", "json", or "auto".
        evidence_used:      Evidence items that were included in the prompt.
        intent:             QueryIntent dict (for answer_type).
        search_confidence:  Confidence from tree_search (0.0–1.0).
        model_name:         The Ollama model that produced the response.
        start_time:         time.time() at request start (for latency metadata).

    Returns:
        Populated QAResponse.
    """
    answer          = raw_text.strip()
    sources: list[SourceReference] = []
    parsed_json: dict[str, Any] | None = None
    answer_type = (intent or {}).get("answer_type", "text_explanation")

    # ── JSON mode ─────────────────────────────────────────────────────────────
    if output_mode in ("json", "auto"):
        parsed_json = _parse_json_from_text(raw_text)
        if parsed_json:
            validated = _validate_json_response(parsed_json)
            answer      = validated["answer"] or answer
            answer_type = validated["answer_type"] or answer_type
            sources     = validated["sources"]
            json_conf   = validated["confidence"]
            quality     = score_answer_quality(answer)
            final_conf  = min(1.0, search_confidence * quality * 1.2 + json_conf * 0.1)

            if not sources:
                sources = build_sources(answer, evidence_used)
            answer = inject_missing_citations(answer, sources)

            return QAResponse(
                query=raw_text,   # overwritten by engine
                answer=answer,
                sources=sources,
                confidence=round(final_conf, 4),
                answer_type=answer_type,
                evidence_used=evidence_used,
                model_used=model_name,
                metadata=_build_metadata(start_time, "json"),
            )

        if output_mode == "json":
            warnings.warn("[qa_engine] JSON mode: could not parse LLM response as JSON")

    # ── Text mode (or JSON fallback) ───────────────────────────────────────────
    sources  = build_sources(answer, evidence_used)
    answer   = inject_missing_citations(answer, sources)
    quality  = score_answer_quality(answer)
    final_conf = min(1.0, search_confidence * quality)

    return QAResponse(
        query=raw_text,   # overwritten by engine
        answer=answer,
        sources=sources,
        confidence=round(final_conf, 4),
        answer_type=answer_type,
        evidence_used=evidence_used,
        model_used=model_name,
        metadata=_build_metadata(start_time, "text"),
    )


def _build_metadata(start_time: float | None, mode: str) -> dict[str, Any]:
    meta: dict[str, Any] = {"output_mode": mode}
    if start_time is not None:
        meta["latency_ms"] = int((time.time() - start_time) * 1000)
    return meta


def not_found_response(
    query: str,
    model_name: str,
    evidence_used: list[dict[str, Any]],
    start_time: float | None = None,
) -> QAResponse:
    """Build a NOT_FOUND QAResponse without calling the LLM."""
    return QAResponse(
        query=query,
        answer=config.NOT_FOUND_PHRASE,
        sources=[],
        confidence=0.0,
        answer_type="not_found",
        evidence_used=evidence_used,
        model_used=model_name,
        metadata=_build_metadata(start_time, "not_found"),
    )
