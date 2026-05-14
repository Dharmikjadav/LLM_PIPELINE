"""Multi-hop LLM planner — opt-in query decomposition for complex
questions that need facts from multiple sections.

Why opt-in: this adds one extra LLM call (the planner) on top of the
existing routing/retrieval/QA pipeline. Latency goes from ~10 s to ~17 s
in the worst case. KPI fast-path queries never reach the planner —
they short-circuit in ``query.py`` before tree search runs.

Pipeline
────────
    query  →  plan()       (one LLM call)
                ↓
              List[SubQuestion]      (1–3 atomic sub-questions)
                ↓
              gather()      (per sub-question: scorer-only tree search +
                            optional KPI lookup. NO per-sub LLM call.)
                ↓
              List[SubAnswer]
                ↓
              synthesize()  (formats a "PLAN + INTERMEDIATE FINDINGS"
                            block to inject above the assembled evidence)

The synthesis block goes into ``QARequest.prepended_evidence`` — the
existing ``ContextAssembler`` path treats that as authoritative ground
truth, so the final QA prompt needs no schema change.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

from lib.json_repair import extract_json
from qa_engine.llm.ollama_client import OllamaQAClient


# Bound the planner's appetite. 3 sub-questions max keeps latency
# predictable; per-sub retrieval is capped at MAX_EVIDENCE_PER_SUB.
MAX_SUB_QUESTIONS = 3
MAX_EVIDENCE_PER_SUB = 5
ALLOWED_KINDS = ("kpi", "trend", "explanation", "table_lookup", "comparison")


@dataclass
class SubQuestion:
    text: str
    expected_kind: str = "explanation"

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "expected_kind": self.expected_kind}


@dataclass
class SubAnswer:
    question: SubQuestion
    short_finding: str = ""
    pages: list[int] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


_PLAN_SYSTEM = (
    "You are a query decomposition assistant for a financial document QA "
    "system. Given a user question, split it into at most 3 atomic "
    "sub-questions, each answerable from a single section. Return a JSON "
    "object only — no markdown, no explanation outside the JSON."
)

_PLAN_USER_TEMPLATE = """Question: {query}
Routing hint: intent={intent_label} entities={entities}

Schema:
{{
  "sub_questions": [
    {{"text": "<atomic sub-question>", "expected_kind": "kpi|trend|explanation|table_lookup|comparison"}}
  ]
}}

Rules:
- Return at most 3 sub-questions, ordered so earlier ones can feed later ones.
- Each sub-question must be self-contained (no pronouns referring to others).
- Return {{"sub_questions": []}} when the question is already atomic.
- expected_kind must be one of the allowed values.
- Output ONLY the JSON object."""


class MultiHopPlanner:
    """Stateless wrapper around plan / gather / synthesize."""

    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        timeout: int = 60,
    ) -> None:
        self.model  = model
        self.client = OllamaQAClient(model=model, host=host, timeout=timeout)
        self._available = self.client.is_available()
        if not self._available:
            warnings.warn(
                f"[planner] Ollama model '{model}' not available at {host}; "
                f"plan() will return [] and the system will answer single-pass."
            )

    # ── Step 1: plan ────────────────────────────────────────────────────────

    def plan(
        self,
        query: str,
        intent: dict[str, Any] | None = None,
    ) -> list[SubQuestion]:
        """Return 0–3 sub-questions for the given query. Empty list means
        the question is already atomic (or the planner isn't available)."""
        if not self._available or not query.strip():
            return []
        intent = intent or {}
        user = _PLAN_USER_TEMPLATE.format(
            query=query.strip(),
            intent_label=intent.get("intent", ""),
            entities=json.dumps(intent.get("entities") or {}, ensure_ascii=False)[:400],
        )
        raw = self.client.generate(_PLAN_SYSTEM, user)
        if not raw.strip():
            return []
        parsed = extract_json(raw)
        if isinstance(parsed, list):
            parsed = parsed[0] if parsed and isinstance(parsed[0], dict) else None
        if not isinstance(parsed, dict):
            return []
        items = parsed.get("sub_questions") or []
        if not isinstance(items, list):
            return []
        out: list[SubQuestion] = []
        for item in items[:MAX_SUB_QUESTIONS]:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            if not text or len(text) < 4:
                continue
            kind_raw = str(item.get("expected_kind", "")).strip().lower()
            kind = kind_raw if kind_raw in ALLOWED_KINDS else "explanation"
            out.append(SubQuestion(text=text, expected_kind=kind))
        return out

    # ── Step 2: gather ──────────────────────────────────────────────────────

    def gather(
        self,
        sub_questions: list[SubQuestion],
        tree_path: str,
        pages_dir: str,
        tables_dir: str | None = None,
        images_dir: str | None = None,
        kpi_dir: str | None = None,
        verbose: bool = False,
    ) -> list[SubAnswer]:
        """Cheap per-sub retrieval. NO LLM calls in this step.

        For each sub-question:
          1. Run scorer-only tree search (the LLM reasoner inside
             tree_search would defeat the "no extra LLM" guarantee).
          2. If kpi_dir is supplied AND the kind is "kpi", try the KPI
             flat-index fast-path for an exact numeric finding.
          3. Take the top-N pages and synthesize a 1–2 sentence finding.
        """
        if not sub_questions:
            return []
        out: list[SubAnswer] = []
        for sq in sub_questions:
            try:
                answer = self._gather_one(
                    sq, tree_path, pages_dir, tables_dir, images_dir, kpi_dir,
                    verbose=verbose,
                )
            except Exception as exc:  # noqa: BLE001 — never break the loop
                warnings.warn(f"[planner] gather failed for '{sq.text}': {exc}")
                answer = SubAnswer(question=sq)
            out.append(answer)
        return out

    def _gather_one(
        self,
        sq: SubQuestion,
        tree_path: str,
        pages_dir: str,
        tables_dir: str | None,
        images_dir: str | None,
        kpi_dir: str | None,
        verbose: bool = False,
    ) -> SubAnswer:
        # ── KPI fast-path for kpi/trend sub-questions ──────────────────────
        if sq.expected_kind in ("kpi", "trend") and kpi_dir:
            from lib.kpi_lookup import looks_like_kpi_query, kpi_lookup  # noqa: PLC0415
            if looks_like_kpi_query(sq.text):
                try:
                    kpi_resp = kpi_lookup(sq.text, kpi_dir=kpi_dir)
                    if kpi_resp and kpi_resp.answer:
                        pages = sorted({
                            int(s.get("page", 0))
                            for s in (kpi_resp.sources or [])
                            if s.get("page")
                        })
                        return SubAnswer(
                            question=sq,
                            short_finding=str(kpi_resp.answer)[:240],
                            pages=pages[:MAX_EVIDENCE_PER_SUB],
                            sources=[
                                f"page {p}" for p in pages[:MAX_EVIDENCE_PER_SUB]
                            ],
                        )
                except Exception:
                    pass  # fall through to tree search

        # ── Tree search (scorer-only — no LLM reasoner) ────────────────────
        from query_engine import QueryEngine  # noqa: PLC0415
        from tree_search import TreeSearcher  # noqa: PLC0415
        sub_intent = QueryEngine(model=self.model, use_llm=False).analyze(sq.text)
        sub_searcher = TreeSearcher(model=self.model, use_llm=False)
        sub_result = sub_searcher.search(
            intent=sub_intent.to_dict() if hasattr(sub_intent, "to_dict") else sub_intent,
            tree_path=tree_path,
            verbose=False,
        )
        nodes = list(sub_result.selected_nodes or [])[: MAX_EVIDENCE_PER_SUB]
        if not nodes:
            return SubAnswer(question=sq)

        # Build the short finding from node titles + summaries.
        pages: set[int] = set()
        snippets: list[str] = []
        for n in nodes:
            sp = int(getattr(n, "start_page", 0) or 0)
            ep = int(getattr(n, "end_page", sp) or sp)
            for p in range(sp, ep + 1):
                pages.add(p)
            title = (getattr(n, "title", "") or "").strip()
            summary = (getattr(n, "summary", "") or "").strip()
            if summary:
                snippets.append(f"{title}: {summary}" if title else summary)
            elif title:
                snippets.append(title)
        finding = " | ".join(snippets[:3])[:240]
        return SubAnswer(
            question=sq,
            short_finding=finding,
            pages=sorted(pages)[:MAX_EVIDENCE_PER_SUB],
            sources=[f"page {p}" for p in sorted(pages)[:MAX_EVIDENCE_PER_SUB]],
        )

    # ── Step 3: synthesize ──────────────────────────────────────────────────

    def synthesize(
        self,
        original_query: str,
        sub_answers: list[SubAnswer],
    ) -> str:
        """Format a prompt-ready text block. Empty when sub_answers is
        empty so the caller can short-circuit."""
        if not sub_answers:
            return ""
        plan_lines = ["=== PLAN ==="]
        plan_lines.append("The user's question requires the following steps:")
        for i, sa in enumerate(sub_answers, 1):
            plan_lines.append(f"  {i}. {sa.question.text}  [{sa.question.expected_kind}]")

        find_lines = ["", "=== INTERMEDIATE FINDINGS ==="]
        any_finding = False
        for i, sa in enumerate(sub_answers, 1):
            if sa.short_finding:
                any_finding = True
                pages_str = (
                    f"  [pages: {', '.join(map(str, sa.pages))}]"
                    if sa.pages else ""
                )
                find_lines.append(f"({i}) {sa.short_finding}{pages_str}")
            else:
                find_lines.append(f"({i}) (no answer surfaced for this sub-question)")

        if not any_finding:
            # When every sub-answer is empty, returning the plan alone
            # is mostly noise; let the caller short-circuit.
            return ""
        return "\n".join(plan_lines + find_lines)
