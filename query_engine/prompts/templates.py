"""
Model-specific LLM prompt templates for query intent analysis.

Three variants — same task, tuned per model architecture:
  LLAMA  → llama3 / llama3.2  (instruction-tuned, follows detailed schemas well)
  QWEN   → qwen2.5            (concise prompts work better; verbose = worse JSON)
  PHI3   → phi3 / phi3.5      (small model; minimal prompt, fewer fields requested)

All variants include:
  - The user's normalized query
  - Pre-detected rule-based hints (reduces hallucination on 3B models)
  - Strict JSON schema with allowed enum values
  - A one-shot example to anchor output format
"""

from __future__ import annotations

# ── Shared constants ───────────────────────────────────────────────────────────

_INTENT_OPTIONS = (
    "definition | summary | comparison | growth_trend | financial_metric | "
    "explanation | yes_no | page_reference | table_lookup"
)

_ANSWER_OPTIONS = (
    "text_explanation | numeric | percentage | table_values | "
    "chart_interpretation | multi_page_reasoning | yes_no"
)

_SHARED_SYSTEM = (
    "You are a precise document query analyzer for a RAG retrieval system. "
    "Your output must be valid JSON only — no markdown, no explanation, no preamble."
)

# ── Llama 3 / 3.2 template ────────────────────────────────────────────────────

LLAMA_SYSTEM = _SHARED_SYSTEM

LLAMA_USER = """\
Analyze this document search query and return structured retrieval intent as JSON.

Query: "{query}"

Pre-detected hints (from rule-based analysis — override if you disagree):
  intent_hint:   "{intent_hint}"
  entity_hints:  {entity_hints}
  keyword_hints: {keyword_hints}

Return EXACTLY this JSON schema (no other text):
{{
  "main_topic": "<primary subject in 2-4 words>",
  "intent": "<one of: {intent_options}>",
  "entities": {{
    "regions":     ["<list of geographic regions>"],
    "companies":   ["<list of company/brand names>"],
    "products":    ["<list of products or services>"],
    "years":       ["<list of years or time periods like FY2021, Q1>"],
    "currencies":  ["<list of currency codes like USD, INR>"],
    "departments": ["<list of business units or functions>"],
    "metrics":     ["<list of financial or business metrics>"]
  }},
  "likely_sections": ["<3-5 document section names where answer likely exists>"],
  "keywords":        ["<3-8 search keywords>"],
  "requires_table_data": <true or false>,
  "requires_comparison": <true or false>,
  "answer_type": "<one of: {answer_options}>",
  "confidence": <0.0 to 1.0>
}}

Example for "What was revenue growth in Asia last year?":
{{
  "main_topic": "revenue growth",
  "intent": "growth_trend",
  "entities": {{"regions": ["Asia"], "companies": [], "products": [],
                "years": [], "currencies": [], "departments": [],
                "metrics": ["revenue", "growth"]}},
  "likely_sections": ["Regional Performance", "Revenue Analysis", "Asia Operations"],
  "keywords": ["revenue", "growth", "Asia", "regional", "sales"],
  "requires_table_data": true,
  "requires_comparison": true,
  "answer_type": "numeric",
  "confidence": 0.91
}}
"""

# ── Qwen 2.5 template ─────────────────────────────────────────────────────────
# Qwen follows shorter, schema-focused prompts better.

QWEN_SYSTEM = _SHARED_SYSTEM

QWEN_USER = """\
Query: "{query}"
Hints: intent="{intent_hint}", entities={entity_hints}, keywords={keyword_hints}

Return JSON with these fields:
- main_topic (string)
- intent (one of: {intent_options})
- entities (object: regions/companies/products/years/currencies/departments/metrics, each a list)
- likely_sections (list of 3-5 strings)
- keywords (list of 3-8 strings)
- requires_table_data (boolean)
- requires_comparison (boolean)
- answer_type (one of: {answer_options})
- confidence (0.0-1.0)

JSON only, no other output."""

# ── Phi-3 / Phi-3.5 template ──────────────────────────────────────────────────
# Phi-3 is a 3.8B model; simple schema with fewer fields performs better.

PHI3_SYSTEM = (
    "You extract structured query intent for document search. "
    "Output valid JSON only."
)

PHI3_USER = """\
Query: "{query}"
Hint: intent may be "{intent_hint}"

Return this JSON:
{{
  "main_topic": "<2-4 word subject>",
  "intent": "<{intent_options}>",
  "entities": {{
    "regions": [], "companies": [], "products": [],
    "years": [], "currencies": [], "departments": [], "metrics": []
  }},
  "likely_sections": ["<section1>", "<section2>", "<section3>"],
  "keywords": ["<kw1>", "<kw2>", "<kw3>"],
  "requires_table_data": false,
  "requires_comparison": false,
  "answer_type": "<{answer_options}>",
  "confidence": 0.8
}}"""

# ── Model → template selector ─────────────────────────────────────────────────

def get_template(model_name: str) -> tuple[str, str]:
    """Return (system_prompt, user_prompt_template) for *model_name*.

    Args:
        model_name: Ollama model name string (e.g. "llama3.2", "qwen2.5:3b").

    Returns:
        Tuple of (system_prompt, user_template) where user_template has
        format-string placeholders: {query}, {intent_hint}, {entity_hints},
        {keyword_hints}, {intent_options}, {answer_options}.
    """
    name = model_name.lower()
    if "qwen" in name:
        return QWEN_SYSTEM, QWEN_USER
    if "phi" in name:
        return PHI3_SYSTEM, PHI3_USER
    # Default: llama (also works for mistral, deepseek, gemma).
    return LLAMA_SYSTEM, LLAMA_USER


def build_user_prompt(
    template: str,
    query: str,
    intent_hint: str,
    entity_hints: dict,
    keyword_hints: list[str],
) -> str:
    """Fill in the user prompt template with actual values."""
    import json
    return template.format(
        query=query,
        intent_hint=intent_hint,
        entity_hints=json.dumps(entity_hints, ensure_ascii=False),
        keyword_hints=json.dumps(keyword_hints, ensure_ascii=False),
        intent_options=_INTENT_OPTIONS,
        answer_options=_ANSWER_OPTIONS,
    )
