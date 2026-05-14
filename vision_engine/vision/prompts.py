"""
Prompt templates for the Ollama vision models.

Each model family has different instruction-following capabilities:
- llava / qwen2-vl / llama3.2-vision → full detailed schema
- phi3   → concise schema (smaller context window)
- moondream → minimal schema (very small model, limited JSON reliability)
"""

from __future__ import annotations

from vision_engine import config

# ── Output schema injected into every prompt ───────────────────────────────────

_SCHEMA = """\
{
  "type": "<bar_chart|line_chart|pie_chart|scatter_chart|table_image|diagram|infographic|photo|logo|screenshot|signature|unknown>",
  "title": "<chart or figure title visible in the image, or empty string>",
  "summary": "<one clear paragraph describing what this visual shows>",
  "labels": {
    "x_axis": "<x-axis label or empty>",
    "y_axis": "<y-axis label or empty>",
    "legend": "<legend text or empty>"
  },
  "key_values": [
    {"label": "<category or data point name>", "value": "<numeric value with unit>"}
  ],
  "insights": [
    "<one business insight per string, max 5>"
  ],
  "confidence": <float 0.0 to 1.0>,
  "chart_type": "<same value as type, kept separate so downstream code can switch on charts only>",
  "x_axis": ["<category-axis label>", "..."],
  "series": [
    {"name": "<legend or series label>", "values": [<numeric, in chart order>]}
  ],
  "trend": "<short qualitative label: increasing|decreasing|flat|mixed|na>",
  "diagram_type": "<flowchart|architecture|org_chart|sequence|network|unknown; empty when not a diagram>",
  "components": [
    {"id": "<short id like A or N1>", "label": "<component name>", "kind": "<storage|process|input|output|decision|service|actor|other>"}
  ],
  "edges": [
    {"from": "<component id>", "to": "<component id>", "label": "<edge label or empty>", "directed": true}
  ],
  "flow_direction": "<top_to_bottom|left_to_right|bottom_to_top|right_to_left|radial|mixed; empty when not a diagram>"
}"""

# ── Full prompt (llava, qwen2-vl, llama3.2-vision) ────────────────────────────

_FULL_SYSTEM = (
    "You are a financial document analyst specialising in charts, graphs, and diagrams. "
    "Always respond with a single valid JSON object — no markdown, no explanation outside the JSON."
)

_FULL_TEMPLATE = """\
{hint}

{ocr_context}

Analyse this image carefully and return ONLY valid JSON matching this exact schema:

{schema}

Rules:
- type must be exactly one of the allowed values.
- key_values: list up to {max_kv} data points you can read directly from the visual.
- insights: list up to {max_ins} business-relevant observations.
- confidence: your certainty 0.0 (guessing) to 1.0 (certain).
- chart_type: same value as type when this is a chart, else "".
- x_axis: a JSON ARRAY of category labels along the X axis. NOT a string.
  Example: ["2021","2022","2023"]. Use [] when this is not a chart.
- series: one entry per data series with NUMERIC values (not strings)
  aligned to x_axis. Example:
    [{"name":"Revenue","values":[1200,1500,1850]}]
  Each ``values`` length should match ``x_axis`` length; pad with null
  if a point is missing.
- trend: a single word — increasing, decreasing, flat, mixed, or na.
- diagram_type: only when the image is a flowchart, architecture diagram,
  org chart, sequence/swimlane diagram, or network diagram. Otherwise "".
- components / edges: only when diagram_type is non-empty. Use stable
  short ids ("A", "N1") so edges can reference them. Cap components at 30
  and edges at 60 — pick the most central nodes if more exist.
- flow_direction: dominant directional flow of the diagram; "" for non-diagrams.
- If you cannot read a field, use "" or [].
- Return ONLY the JSON object. No text before or after."""


# ── Concise prompt (phi3, smaller models) ─────────────────────────────────────

_CONCISE_TEMPLATE = """\
{hint}

Return JSON only:
{schema}

{ocr_context}
Max {max_kv} key_values. Max {max_ins} insights. No text outside JSON."""


# ── Minimal prompt (moondream) ────────────────────────────────────────────────

_MINIMAL_TEMPLATE = """\
Describe this image as JSON:
{{"type":"...","title":"...","summary":"...","key_values":[],"insights":[],"confidence":0.0,"chart_type":"","x_axis":[],"series":[],"trend":""}}
For charts, also fill chart_type, x_axis (a JSON array, e.g. ["2021","2022"]),
series (e.g. [{{"name":"Revenue","values":[1200,1500]}}]) and trend
(increasing|decreasing|flat|mixed|na). Use [] for non-charts.
{ocr_context}"""


# ── Follow-up / query prompt ──────────────────────────────────────────────────

_FOLLOWUP_TEMPLATE = """\
Looking at this image, answer the following question concisely:

Question: {question}

If the answer involves numbers or comparisons, extract them precisely from the visual.
Return a JSON object: {{"answer": "...", "confidence": 0.0}}"""


# ── Public functions ───────────────────────────────────────────────────────────

def get_analysis_prompt(visual_hint: str, ocr_text: str) -> str:
    """Return the full analysis prompt for llava / qwen2-vl / llama3.2-vision."""
    ocr_context = ""
    if ocr_text.strip():
        snippet = ocr_text.strip()[: config.OCR_CONTEXT_CHARS]
        ocr_context = f"Text detected in this image (via OCR):\n{snippet}\n"

    return _FULL_TEMPLATE.format(
        hint=visual_hint,
        ocr_context=ocr_context,
        schema=_SCHEMA,
        max_kv=config.MAX_KEY_VALUES,
        max_ins=config.MAX_INSIGHTS,
    )


def get_concise_prompt(visual_hint: str, ocr_text: str) -> str:
    """Return the concise prompt for phi3 and similar models."""
    ocr_context = ""
    if ocr_text.strip():
        snippet = ocr_text.strip()[: config.OCR_CONTEXT_CHARS // 2]
        ocr_context = f"OCR text: {snippet}"

    return _CONCISE_TEMPLATE.format(
        hint=visual_hint,
        schema=_SCHEMA,
        ocr_context=ocr_context,
        max_kv=config.MAX_KEY_VALUES,
        max_ins=config.MAX_INSIGHTS,
    )


def get_minimal_prompt(ocr_text: str) -> str:
    """Return the minimal prompt for moondream and very small models."""
    ocr_context = ""
    if ocr_text.strip():
        snippet = ocr_text.strip()[:200]
        ocr_context = f"OCR text: {snippet}"
    return _MINIMAL_TEMPLATE.format(ocr_context=ocr_context)


def get_page_render_prompt(ocr_text: str) -> tuple[str, str]:
    """Return (system, user) prompt for analysing a full rendered PDF page.

    Used when the entire page is rendered as a bitmap so vector graphics
    (donut charts, bar charts, dashboard tiles) are captured — pdf_parser
    can't extract these as embedded images.

    The schema is intentionally focused on the ``categories`` → ``items``
    shape, which proved best (14/15 recall) on the Divi's FY24-25
    performance-highlights dashboard. Earlier, asking the model for
    categories + flat key_values + chart fields + diagram fields in one
    shot dropped accuracy to ~7/15 because the model fragmented its
    attention across many optional output fields. Chart-only pages are
    handled by the region path (``analyze_image`` + ``get_prompt_for_model``)
    which keeps the full chart schema.

    For text-only pages the model returns empty ``categories`` and the
    caller falls back to OCR.
    """
    ocr_block = ""
    if ocr_text.strip():
        snippet = ocr_text.strip()[:400]
        ocr_block = f"\nText detected on this page (via OCR):\n{snippet}\n"

    system = (
        "You are reading a full page from a corporate annual report. "
        "The page is usually an infographic / dashboard with KPI tiles "
        "grouped by category column. Always respond with a single valid "
        "JSON object — no markdown, no text outside JSON."
    )

    user = f"""\
Extract every KPI on this page into the JSON schema below.
{ocr_block}
SCHEMA (strict JSON, no prose):

{{
  "type": "<infographic|bar_chart|line_chart|pie_chart|donut_chart|table_image|diagram|mixed|unknown>",
  "title": "<headline title visible on the page, or empty>",
  "summary": "<one paragraph describing what this page shows>",
  "categories": [
    {{
      "name": "<column header, e.g. FINANCIAL, OPERATIONAL, ENVIRONMENTAL, SOCIAL, GOVERNANCE>",
      "items": [
        {{"label": "<KPI label>", "value": "<numeric value as printed>", "unit": "<crores|GJ|KL|MT|TCO2e|million|%|empty>"}}
      ]
    }}
  ],
  "insights": ["<one key business observation per string>"],
  "confidence": <0.0 to 1.0>
}}

RULES:
- Read every tile on the page. Do not omit any.
- Preserve the EXACT printed value, including the leading symbol and
  commas. Examples: "₹9,550", "₹2,929", "₹2,209", "~34,870", "~92,130",
  "83.20", "2/10", "100%". Never drop digits from a number.
- The unit goes in its own field ("crores", "GJ", "KL", "%", "MT",
  "TCO2e", "million", "" for ratios).
- A KPI label is the descriptive text below the number (e.g. "Total
  income", "Profit before tax", "Women Directors").
- The category is the column header above the tile (FINANCIAL,
  OPERATIONAL, ENVIRONMENTAL, SOCIAL, GOVERNANCE).
- If a category has prose bullets (e.g. OPERATIONAL listing
  achievements rather than numbers), put each bullet as one item with
  label=<bullet text>, value="", unit="".
- confidence: 0.9 when every tile is clearly readable, lower if any
  values were unclear.
- Output ONLY the JSON object. No commentary."""

    return system, user


def get_followup_prompt(question: str) -> str:
    """Return a follow-up query prompt for answering specific questions."""
    return _FOLLOWUP_TEMPLATE.format(question=question)


def get_prompt_for_model(
    model_name: str,
    visual_hint: str,
    ocr_text: str,
) -> tuple[str, str]:
    """Select the appropriate prompt and system message for a given model.

    Args:
        model_name:  The Ollama model name (e.g. "llava", "moondream").
        visual_hint: One-sentence type hint from the visual detector.
        ocr_text:    OCR text from the image.

    Returns:
        (system_prompt, user_prompt) tuple.
    """
    mn = model_name.lower()

    if "moondream" in mn:
        return ("", get_minimal_prompt(ocr_text))

    if "phi" in mn:
        return (_FULL_SYSTEM, get_concise_prompt(visual_hint, ocr_text))

    # Default: llava, qwen, llama-vision, bakllava, minicpm-v, etc.
    return (_FULL_SYSTEM, get_analysis_prompt(visual_hint, ocr_text))
