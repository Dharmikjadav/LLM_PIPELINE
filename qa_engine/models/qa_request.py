"""
QARequest and RetrievedPage — input schema for the Final QA Engine.

Supports two input styles:
1. User's simplified format: {"user_query": "...", "retrieved_pages": [...]}
2. Pipeline format: SearchResult + QueryIntent dicts passed directly to engine.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievedPage:
    """A single page of evidence supplied to the QA engine."""

    page_number: int
    section: str                           # node/section title this page belongs to
    text: str = ""                         # page body text
    tables: list[dict[str, Any]] = field(default_factory=list)   # ExtractedTable.to_dict()
    images: list[dict[str, Any]] = field(default_factory=list)   # ImageAnalysis.to_dict()
    node_summary: str = ""                 # pre-computed SearchNode summary
    score: float = 0.0                     # relevance score from tree search
    parent_section: str = ""               # ancestor heading chain — added so
                                           # the assembler can render "Parent >
                                           # Section — Page N" instead of an
                                           # isolated section title

    # ── Factory ────────────────────────────────────────────────────────────────

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "RetrievedPage":
        """Build from the user's simplified input dict."""
        return RetrievedPage(
            page_number=int(d.get("page_number", 0)),
            section=str(d.get("section", "")),
            text=str(d.get("text", "")),
            tables=list(d.get("tables", [])),
            images=list(d.get("images", [])),
            node_summary=str(d.get("node_summary", "")),
            score=float(d.get("score", 0.0)),
            parent_section=str(d.get("parent_section", "")),
        )

    @staticmethod
    def from_search_node(node: dict[str, Any]) -> "RetrievedPage":
        """Build a skeleton RetrievedPage from a SearchNode dict.

        The text/tables/images will be empty until enriched by page_loader.
        """
        return RetrievedPage(
            page_number=int(node.get("start_page", 0)),
            section=str(node.get("title", "")),
            text="",
            tables=[],
            images=[],
            node_summary=str(node.get("summary", "")),
            score=float(node.get("score", 0.0)),
        )

    def has_content(self) -> bool:
        """Return True if this page has any evidence worth sending to the LLM."""
        return bool(self.text or self.tables or self.images or self.node_summary)


@dataclass
class QARequest:
    """Complete input to the QA engine."""

    user_query: str
    retrieved_pages: list[RetrievedPage] = field(default_factory=list)
    intent: dict[str, Any] | None = None         # QueryIntent.to_dict()
    search_result: dict[str, Any] | None = None  # SearchResult.to_dict() (metadata)
    output_mode: str = "text"                    # "text" | "json" | "auto"
    budget_overrides: dict[str, float] | None = None
    # ↑ Optional per-type budget fractions from ``lib.query_router.route_query``
    # (e.g. {"TABLE_BUDGET_FRACTION": 0.7, ...}). When present, ContextAssembler
    # uses these instead of the defaults in qa_engine/config.py.
    prepended_evidence: str = ""
    # ↑ Pre-formatted text block to inject ABOVE the assembled evidence — used
    # by query.py to inject KPI rows (kpi_engine output) when a question is
    # routed to ROUTE_KPI. Bypasses the per-type budget; assumed already
    # length-bounded by the caller (a few hundred chars per row, ~12 rows max).

    # ── Factory ────────────────────────────────────────────────────────────────

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "QARequest":
        """Parse the user's simplified JSON input format.

        Expected format::

            {
              "user_query": "What was Asia revenue growth in 2024?",
              "retrieved_pages": [
                  {"page_number": 42, "section": "Regional Revenue",
                   "text": "...", "tables": [], "images": []}
              ]
            }
        """
        pages = [
            RetrievedPage.from_dict(p)
            for p in d.get("retrieved_pages", [])
        ]
        return QARequest(
            user_query=str(d.get("user_query", "")),
            retrieved_pages=pages,
            intent=d.get("intent"),
            search_result=d.get("search_result"),
            output_mode=str(d.get("output_mode", "text")),
        )

    @staticmethod
    def from_search_result(
        search_result: dict[str, Any],
        intent: dict[str, Any] | None = None,
        output_mode: str = "text",
    ) -> "QARequest":
        """Build a QARequest from a SearchResult dict (skeleton — no page content yet)."""
        query = search_result.get("query", "")
        nodes = search_result.get("selected_nodes", [])
        pages = [RetrievedPage.from_search_node(n) for n in nodes]
        return QARequest(
            user_query=query,
            retrieved_pages=pages,
            intent=intent,
            search_result=search_result,
            output_mode=output_mode,
        )
