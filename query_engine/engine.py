"""
QueryEngine — the public API for Step 4: Query Understanding Engine.

Pipeline per query
──────────────────
1.  normalize(query)                 → clean text
2.  classify_intent(normalized)      → rule_intent
3.  extract_entities(normalized)     → rule_entities
4.  extract_keywords(...)            → rule_keywords
5.  predict_sections(...)            → rule_sections
6.  OllamaQueryParser.parse(...)     → llm_result  (or None if unavailable)
7.  merge(llm_result, rule_results)  → final dict
8.  Return QueryIntent(**final)

Merge strategy
──────────────
LLM wins for: main_topic, intent, answer_type, confidence, entities (merged),
              likely_sections, keywords (merged).
Rule-based fills any field the LLM left empty or returned an invalid value for.
If Ollama is down: 100% rule-based, confidence set to 0.5, fallback_used=True.
"""

from __future__ import annotations

import json
import time
from typing import Any

from query_engine.entity_extractor import extract_entities, extract_keywords
from query_engine.intent_classifier import (
    classify_intent,
    infer_answer_type,
    intent_requires_comparison,
    intent_requires_table,
)
from query_engine.kpi_lookup_router import KpiLookupMatch, detect as detect_kpi_lookup
from query_engine.models.query_intent import QueryIntent
from query_engine.parser import OllamaQueryParser
from query_engine.section_predictor import predict_sections
from query_engine.utils.normalizer import normalize

DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_HOST = "http://localhost:11434"
DEFAULT_TIMEOUT = 60


class QueryEngine:
    """Analyse a natural language query and return a structured QueryIntent."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str = DEFAULT_HOST,
        timeout: int = DEFAULT_TIMEOUT,
        use_llm: bool = True,
    ) -> None:
        self.model = model
        self.use_llm = use_llm
        self._parser = OllamaQueryParser(model=model, host=host, timeout=timeout) if use_llm else None

    # ── Public API ─────────────────────────────────────────────────────────────

    def analyze(self, query: str) -> QueryIntent:
        """Convert a raw user query into a structured QueryIntent.

        Args:
            query: Raw natural language question.

        Returns:
            QueryIntent instance ready for Step 5 (Tree Search).
        """
        t0 = time.perf_counter()
        original = query.strip()

        # ── 1. Normalize ───────────────────────────────────────────────────────
        normalized = normalize(original)

        # ── 1.5. Sector-aware kpi_lookup short-circuit ────────────────────────
        # When the query unambiguously names a KPI alias *and* a period
        # ("R&D as % of revenue for FY24"), skip the LLM and emit a
        # kpi_lookup intent directly. The QA layer will pull the value
        # from kpis_published.json instead of running evidence assembly.
        kpi_match: KpiLookupMatch | None = detect_kpi_lookup(original)

        # ── 2–5. Rule-based analysis ───────────────────────────────────────────
        rule_intent = classify_intent(normalized)
        rule_entities = extract_entities(normalized)
        rule_keywords = extract_keywords(normalized, rule_entities)
        rule_sections = predict_sections(rule_intent, rule_entities, rule_keywords)
        rule_table = intent_requires_table(rule_intent, normalized)
        rule_compare = intent_requires_comparison(rule_intent, normalized)
        rule_answer_type = infer_answer_type(rule_intent, normalized)

        # ── 6. LLM analysis ───────────────────────────────────────────────────
        llm_result: dict[str, Any] | None = None
        fallback_used = True

        if self._parser is not None:
            llm_result = self._parser.parse(
                query=normalized,
                intent_hint=rule_intent,
                entity_hints=rule_entities,
                keyword_hints=rule_keywords,
            )
            fallback_used = llm_result is None

        # ── 7. Merge ───────────────────────────────────────────────────────────
        final = _merge(
            llm=llm_result,
            rule_intent=rule_intent,
            rule_entities=rule_entities,
            rule_keywords=rule_keywords,
            rule_sections=rule_sections,
            rule_table=rule_table,
            rule_compare=rule_compare,
            rule_answer_type=rule_answer_type,
            fallback_used=fallback_used,
        )

        total_ms = int((time.perf_counter() - t0) * 1000)
        llm_ms = llm_result.pop("_latency_ms", 0) if llm_result else 0

        meta: dict[str, Any] = {
            "model": self.model if not fallback_used else "rule-based",
            "total_latency_ms": total_ms,
            "llm_latency_ms": llm_ms,
            "fallback_used": fallback_used,
        }

        # Apply the kpi_lookup override AFTER the merge so the rule /
        # LLM intent fields are still recorded in metadata for audit.
        intent_str = final["intent"]
        confidence = final["confidence"]
        if kpi_match is not None:
            meta["kpi_lookup"] = {
                "kpi_canonical": kpi_match.kpi_canonical,
                "kpi_label":     kpi_match.kpi_label,
                "matched_term":  kpi_match.matched_term,
                "sector":        kpi_match.sector,
                "period":        kpi_match.period,
                "router_confidence": kpi_match.confidence,
                "previous_intent": intent_str,
            }
            intent_str = "kpi_lookup"
            # Take the higher of the LLM/rule confidence and the router's.
            confidence = max(confidence, kpi_match.confidence)

        return QueryIntent(
            original_query=original,
            normalized_query=normalized,
            main_topic=final["main_topic"],
            intent=intent_str,
            entities=final["entities"],
            likely_sections=final["likely_sections"],
            keywords=final["keywords"],
            requires_table_data=final["requires_table_data"],
            requires_comparison=final["requires_comparison"],
            answer_type=final["answer_type"],
            priority_pages=[],
            confidence=confidence,
            metadata=meta,
        )


# ── Merge helper ───────────────────────────────────────────────────────────────

def _merge(
    llm: dict | None,
    rule_intent: str,
    rule_entities: dict,
    rule_keywords: list[str],
    rule_sections: list[str],
    rule_table: bool,
    rule_compare: bool,
    rule_answer_type: str,
    fallback_used: bool,
) -> dict[str, Any]:
    """Produce the final field dict by merging LLM and rule-based results."""
    if llm is None:
        # Pure rule-based.
        return {
            "main_topic": _topic_from_keywords(rule_keywords),
            "intent": rule_intent,
            "entities": rule_entities,
            "likely_sections": rule_sections,
            "keywords": rule_keywords,
            "requires_table_data": rule_table,
            "requires_comparison": rule_compare,
            "answer_type": rule_answer_type,
            "confidence": 0.5,
        }

    # LLM result available — use LLM for primary fields, rules as backstop.
    sections = llm.get("likely_sections") or rule_sections
    keywords = llm.get("keywords") or rule_keywords

    # Supplement LLM sections with rule-based ones not already present.
    for s in rule_sections:
        if s not in sections:
            sections.append(s)

    return {
        "main_topic":          llm.get("main_topic") or _topic_from_keywords(rule_keywords),
        "intent":              llm.get("intent", rule_intent),
        "entities":            llm.get("entities", rule_entities),
        "likely_sections":     sections[:5],
        "keywords":            keywords[:8],
        "requires_table_data": llm.get("requires_table_data", rule_table),
        "requires_comparison": llm.get("requires_comparison", rule_compare),
        "answer_type":         llm.get("answer_type", rule_answer_type),
        "confidence":          llm.get("confidence", 0.75),
    }


def _topic_from_keywords(keywords: list[str]) -> str:
    """Derive a topic string from the first two significant keywords."""
    return " ".join(keywords[:2]) if keywords else "general"
