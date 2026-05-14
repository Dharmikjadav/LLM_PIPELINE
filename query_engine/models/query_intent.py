"""
QueryIntent — the structured output of the Query Understanding Engine.

Every field is used by Step 5 (Tree Search) to narrow the search space
before traversing the document tree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


INTENT_TYPES: frozenset[str] = frozenset({
    "definition",
    "summary",
    "comparison",
    "growth_trend",
    "financial_metric",
    "explanation",
    "yes_no",
    "page_reference",
    "table_lookup",
    "metadata_lookup",   # short factual: CIN, Scrip Code, GSTIN, Email, …
    "kpi_lookup",        # sector-aware KPI lookup (Step 10) — answered
                         # directly from kpis_published.json without an LLM.
})

ANSWER_TYPES: frozenset[str] = frozenset({
    "text_explanation",
    "numeric",
    "percentage",
    "table_values",
    "chart_interpretation",
    "multi_page_reasoning",
    "yes_no",
})

_EMPTY_ENTITIES: dict[str, list] = {
    "regions": [],
    "companies": [],
    "products": [],
    "years": [],
    "currencies": [],
    "departments": [],
    "metrics": [],
}


@dataclass
class QueryIntent:
    original_query: str
    normalized_query: str
    main_topic: str
    intent: str                        # one of INTENT_TYPES
    entities: dict[str, list[str]]     # keys match _EMPTY_ENTITIES
    likely_sections: list[str]
    keywords: list[str]
    requires_table_data: bool
    requires_comparison: bool
    answer_type: str                   # one of ANSWER_TYPES
    priority_pages: list[int] = field(default_factory=list)   # filled by Step 5
    confidence: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)

    # ── Serialisation ──────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_query": self.original_query,
            "normalized_query": self.normalized_query,
            "main_topic": self.main_topic,
            "intent": self.intent,
            "entities": self.entities,
            "likely_sections": self.likely_sections,
            "keywords": self.keywords,
            "requires_table_data": self.requires_table_data,
            "requires_comparison": self.requires_comparison,
            "answer_type": self.answer_type,
            "priority_pages": self.priority_pages,
            "confidence": round(self.confidence, 4),
            "metadata": self.metadata,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "QueryIntent":
        return QueryIntent(
            original_query=d.get("original_query", ""),
            normalized_query=d.get("normalized_query", ""),
            main_topic=d.get("main_topic", ""),
            intent=d.get("intent", "explanation"),
            entities=d.get("entities", dict(_EMPTY_ENTITIES)),
            likely_sections=d.get("likely_sections", []),
            keywords=d.get("keywords", []),
            requires_table_data=bool(d.get("requires_table_data", False)),
            requires_comparison=bool(d.get("requires_comparison", False)),
            answer_type=d.get("answer_type", "text_explanation"),
            priority_pages=d.get("priority_pages", []),
            confidence=float(d.get("confidence", 0.5)),
            metadata=d.get("metadata", {}),
        )

    def empty_entities(self) -> dict[str, list]:
        return {k: [] for k in _EMPTY_ENTITIES}
