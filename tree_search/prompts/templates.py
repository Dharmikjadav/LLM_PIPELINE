"""
LLM prompt templates for tree navigation decisions.

Two prompts are used per search:
  1. SELECT_NODES  — given candidate nodes, which to explore?
  2. REASON        — given selected nodes + path, explain why.

Model variants: llama / qwen / phi3 (same pattern as query_engine).
"""

from __future__ import annotations

import json

# ── System prompt ──────────────────────────────────────────────────────────────

_SYSTEM = (
    "You are a document navigation expert for a RAG retrieval system. "
    "You reason like a senior analyst reading a Table of Contents. "
    "Output only valid JSON. No explanation outside the JSON."
)

# ── Node selection prompt ──────────────────────────────────────────────────────

_SELECT_TEMPLATE = """\
A user asked: "{query}"

Query analysis:
  main_topic: {main_topic}
  intent: {intent}
  keywords: {keywords}
  likely_sections: {likely_sections}
  entities: {entities}

Candidate document nodes (from the document tree):
{nodes_json}

Task: Select the node IDs that are most likely to contain the answer.
Rules:
- Select 1 to {max_select} nodes maximum.
- Prefer nodes whose title matches the query topic or likely_sections.
- Prefer nodes with higher pre_score (pre-calculated text similarity).
- For comparison queries (comparing two things), select nodes covering BOTH.
- Ignore nodes that are clearly unrelated (different topic, different section).
- If no node is relevant, return an empty list.

Return JSON only:
{{
  "selected_ids": ["<node_id>", ...],
  "reasoning": "<one sentence why these nodes>"
}}"""

# ── Child selection prompt (for deep tree traversal) ──────────────────────────

_CHILD_SELECT_TEMPLATE = """\
Query: "{query}"
We are inside section: "{parent_title}"

Children of this section:
{children_json}

Which children contain the answer? Select 1-{max_select} by node_id.
Return JSON:
{{
  "selected_ids": ["<node_id>", ...],
  "reasoning": "<one sentence>"
}}"""

# ── Reasoning generation prompt ────────────────────────────────────────────────

_REASON_TEMPLATE = """\
Query: "{query}"

Search path taken: {search_path}

Selected document nodes:
{nodes_json}

Write one clear sentence explaining why these nodes were selected to answer the query.
Return JSON:
{{"reasoning": "<explanation>"}}"""

# ── Phi-3 simplified variants (shorter = better for 3.8B model) ───────────────

_PHI3_SELECT = """\
Query: "{query}"
Topic: {main_topic} | Intent: {intent} | Keywords: {keywords}
Nodes:
{nodes_simple}
Select node IDs most relevant to query. Max {max_select}.
JSON: {{"selected_ids": [...], "reasoning": "..."}}"""

_PHI3_REASON = """\
Query: "{query}" | Path: {search_path} | Nodes: {titles}
One sentence why these nodes answer the query.
JSON: {{"reasoning": "..."}}"""


# ── Public API ─────────────────────────────────────────────────────────────────

def get_select_prompt(model: str, query: str, intent: dict,
                      nodes: list[dict], max_select: int = 3) -> tuple[str, str]:
    """Return (system, user) prompts for node selection."""
    name = model.lower()
    if "phi" in name:
        simple = "\n".join(
            f"  [{n['node_id']}] {n['title']} (score:{n.get('pre_score',0):.2f})"
            for n in nodes
        )
        user = _PHI3_SELECT.format(
            query=query,
            main_topic=intent.get("main_topic", ""),
            intent=intent.get("intent", ""),
            keywords=", ".join(intent.get("keywords", [])),
            nodes_simple=simple,
            max_select=max_select,
        )
    else:
        nodes_json = json.dumps(nodes, indent=2, ensure_ascii=False)
        user = _SELECT_TEMPLATE.format(
            query=query,
            main_topic=intent.get("main_topic", ""),
            intent=intent.get("intent", ""),
            keywords=json.dumps(intent.get("keywords", []), ensure_ascii=False),
            likely_sections=json.dumps(intent.get("likely_sections", []), ensure_ascii=False),
            entities=json.dumps(intent.get("entities", {}), ensure_ascii=False),
            nodes_json=nodes_json,
            max_select=max_select,
        )
    return _SYSTEM, user


def get_child_select_prompt(model: str, query: str, parent_title: str,
                            children: list[dict], max_select: int = 3) -> tuple[str, str]:
    """Return (system, user) prompts for child node selection."""
    children_json = json.dumps(children, indent=2, ensure_ascii=False)
    user = _CHILD_SELECT_TEMPLATE.format(
        query=query,
        parent_title=parent_title,
        children_json=children_json,
        max_select=max_select,
    )
    return _SYSTEM, user


def get_reason_prompt(model: str, query: str, search_path: list[str],
                      nodes: list[dict]) -> tuple[str, str]:
    """Return (system, user) prompts for reasoning generation."""
    name = model.lower()
    if "phi" in name:
        user = _PHI3_REASON.format(
            query=query,
            search_path=" → ".join(search_path),
            titles=", ".join(n["title"] for n in nodes),
        )
    else:
        user = _REASON_TEMPLATE.format(
            query=query,
            search_path=" → ".join(search_path),
            nodes_json=json.dumps(nodes, indent=2, ensure_ascii=False),
        )
    return _SYSTEM, user
