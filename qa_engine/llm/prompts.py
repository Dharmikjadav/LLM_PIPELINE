"""
Multi-model prompt templates for the Final QA Engine.

Follows the same model-selection pattern as query_engine/prompts/templates.py:
- llama / mistral / gemma / deepseek → full detailed template
- qwen   → concise template (verbose prompts hurt qwen JSON reliability)
- phi3   → minimal template (small context window, fewer instructions)

All templates share the same anti-hallucination system prompt.
"""

from __future__ import annotations

from typing import Any

from qa_engine import config

# ── Unified system prompt (project-standard, applies to every model) ──────────
# Single reasoning prompt used for all QA requests. Temperature=0.0 enforces
# determinism; the rules here take precedence over any per-model user template.

_SYSTEM_PROMPT = """\
You are a document QA assistant. Relevant pages have already been retrieved \
for you; your only job is to read the evidence below and extract the answer.

Rules:
- Use ONLY the provided evidence. No external knowledge, no guessing.
- Prefer tables for numeric facts, text for explanations, charts for trends.
- A "=== KPI QUICK REFERENCE ===" or "=== VERIFIED CALCULATIONS ===" block, \
when present at the top of the evidence, is the AUTHORITATIVE numeric ground \
truth — prefer those values for any numeric question and cite the page \
number shown in the bracket metadata. Use the table evidence only to \
corroborate or to fill in metrics not present in the KPI block.
- Cite the page number for every fact you state.
- If multiple pages contribute, combine them; do not invent connections.
- Each table fact is given as: <row label> | <column header> = <value>. \
When you cite a value, name BOTH the row label and the column header \
exactly as written — never swap them, never drop one.
- For table-lookup questions, list every fact relevant to the question; \
do not summarise or skip rows.
- LABEL DISCIPLINE: when the question quotes a specific labelled metric \
(e.g. "Total employees (D + E)", "Total income", "Profit before tax"), \
find that EXACT label string in the evidence and return the value that \
sits immediately next to it. NEVER substitute a value from a similarly \
named but different label. For example: "Total employees (D + E)" is \
NOT the same as "Total differently abled employees (D + E)", "Total \
workers", or "Total differently abled workers" — each has its own \
distinct number. If the exact label appears in BOTH text and a \
chart/categories block on the same page, both should agree on the \
value; if they disagree, the page text wins and the chart is treated \
as unreliable. If the exact label appears in neither, reply with the \
not-found sentence below.
- SCOPE DISCIPLINE: answer ONLY what was asked. When the question is \
about ONE labelled metric or ONE table, do NOT pad the answer with \
unrelated facts from other pages (e.g. revenue, profit, environmental \
KPIs, governance metrics, complaint counts). Off-topic facts are \
wrong even when individually true. Cite only the page(s) that contain \
the answer to the question; do not list pages that contain \
tangentially-related data.
- TABLE / EXTRACT FORMAT: when the question uses words like "extract", \
"details of", "list", "give me the values for", "row of", or quotes \
a row label from a table (e.g. "Total employees (D + E)"), present \
the answer as a plain-text key : value list, one per line, indented \
two spaces under the requested label. Use the column headers from \
the evidence as the keys. Use only the rows the question asked \
about. Example for "Total employees (D + E)":\n  Total employees (D + E):\n    Total (A): 11,276\n    Male No. (B): 9,583\n    Male % (B/A): 84.99%\n    Female No. (C): 1,693\n    Female % (C/A): 15.01%\n  Source: Page 28\n  Do not wrap this list in prose. Do not add summary commentary above or below it.
- For definition / explanation / "tell me about" / "details of" questions, \
quote the relevant sentences from the page text VERBATIM (you may shorten \
with "..." if a sentence is very long, but do not paraphrase or summarise). \
Combine sentences from up to 3 pages if they all bear on the answer; cite \
each one. A vague one-line summary is a wrong answer for these questions.
- If the evidence does not contain the answer, reply exactly: \
"Not found in document."

Output format (plain text, no preamble, no markdown headers):

Final Answer:
* <fact 1, with page citation>
* <fact 2, with page citation>

Source:
* Page <N> (Text|Table|Chart)

Confidence:
* <float between 0.0 and 1.0>"""

# ── Full template (llama, mistral, gemma, deepseek) ────────────────────────────

_LLAMA_USER = """\
Question: {query}

Query type: {intent_hint}

{evidence_block}

Instructions:
- Read the evidence above carefully.
- Answer the question using ONLY the evidence provided.
- Cite page numbers for every fact you state.
- If tables are present, extract exact numbers from them.
- If the answer is missing, say: "Not found in document."

{output_format}"""

# ── Concise template (qwen2.5) ─────────────────────────────────────────────────

_QWEN_USER = """\
Question: {query}
Type: {intent_hint}

{evidence_block}

Answer using only the evidence. Cite page numbers. \
If missing: "Not found in document."
{output_format}"""

# ── Minimal template (phi3, phi3.5) ───────────────────────────────────────────

_PHI3_USER = """\
{evidence_block}

Q: {query}
Rules: evidence only, cite pages, if missing say "Not found in document."
{output_format}"""

# ── JSON output schema (appended when output_mode="json") ─────────────────────

_JSON_FORMAT = """\
Return ONLY a JSON object with this exact schema (no text outside the JSON):
{
  "answer": "<concise grounded answer with page citations>",
  "sources": [{"page": <int>, "section": "<str>", "element": "<Table|Text|Chart>"}],
  "confidence": <float 0.0-1.0>,
  "answer_type": "<numeric|text_explanation|comparison|growth_trend|yes_no|not_found>"
}"""

_TEXT_FORMAT = "Return plain text only. No JSON."

# ── Intent hint mapping ────────────────────────────────────────────────────────

_INTENT_HINTS: dict[str, str] = {
    "financial_metric": "This is a financial metric lookup question (prefer table data).",
    "growth_trend":     "This is a growth/trend question (look for % values and comparisons).",
    "comparison":       "This is a comparison question (list values for each entity with page citations).",
    "table_lookup":     "This is a table lookup question (extract exact values from tables).",
    "definition":       "This is a definition/explanation question.",
    "summary":          "This is a summary question (synthesise across all evidence).",
    "explanation":      "This is an explanation question.",
    "yes_no":           "This is a yes/no question (answer Yes or No with supporting evidence).",
    "page_reference":   "This is a page reference question.",
}

_DEFAULT_HINT = "This is a document question (use only the provided evidence)."


def _intent_hint(intent: dict[str, Any] | None) -> str:
    if intent is None:
        return _DEFAULT_HINT
    intent_type = intent.get("intent", "")
    return _INTENT_HINTS.get(intent_type, _DEFAULT_HINT)


# ── Public API ─────────────────────────────────────────────────────────────────

def get_qa_template(model_name: str) -> tuple[str, str]:
    """Return (system_prompt, user_prompt_template) for the given model.

    Args:
        model_name: Ollama model name (e.g. "llama3.2:3b", "qwen2.5", "phi3").

    Returns:
        (system_prompt, user_template) — template has {query}, {intent_hint},
        {evidence_block}, {output_format} placeholders.
    """
    mn = model_name.lower()
    if "qwen" in mn:
        return _SYSTEM_PROMPT, _QWEN_USER
    if "phi" in mn:
        return _SYSTEM_PROMPT, _PHI3_USER
    # Default: llama, mistral, gemma, deepseek, etc.
    return _SYSTEM_PROMPT, _LLAMA_USER


def build_prompt(
    query: str,
    intent: dict[str, Any] | None,
    evidence_block: str,
    output_mode: str = "text",
    model_name: str = config.OLLAMA_MODEL,
) -> tuple[str, str]:
    """Build the (system_prompt, user_prompt) pair ready for Ollama.

    Args:
        query:          User's question.
        intent:         QueryIntent dict (optional).
        evidence_block: Assembled evidence string from ContextAssembler.
        output_mode:    "text" or "json".
        model_name:     Ollama model name.

    Returns:
        (system_prompt, user_prompt) — both strings.
    """
    if not evidence_block:
        # No evidence at all — short-circuit.
        evidence_block = "(No evidence retrieved for this query.)"

    output_format = _JSON_FORMAT if output_mode == "json" else _TEXT_FORMAT
    hint          = _intent_hint(intent)
    system_p, user_template = get_qa_template(model_name)

    user_p = user_template.format(
        query=query,
        intent_hint=hint,
        evidence_block=evidence_block,
        output_format=output_format,
    )
    return system_p, user_p
