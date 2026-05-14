"""
Ollama LLM integration for document hierarchy semantic analysis.

Two-phase strategy (scalable to 500+ page documents):

Phase 1 — Font-size mapping (cheap, one LLM call):
  Send a *representative sample* of headings (first page headings + unique
  font-size/bold combos, capped at 60 items) and ask the LLM to map each
  unique (font_size, is_bold) combination to a semantic level:
      title | chapter | subchapter | section | subsection | ignore

Phase 2 — Apply mapping:
  All headings are classified using the mapping table without further LLM
  calls, keeping cost and latency linear in the number of unique font styles,
  not in the number of headings.

Fallback:
  If Ollama is unreachable or returns invalid JSON, rule-based classification
  (by Step-1 heading level 1/2/3) is used so the pipeline never blocks.
"""

from __future__ import annotations

import json
import re
import time
import warnings
from typing import Any

from lib.ollama_client import OllamaClient

# ── Default configuration (overridable in OllamaAnalyzer.__init__) ────────────
DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_TIMEOUT = 120       # seconds per request
MAX_SAMPLE_HEADINGS = 60    # max headings sent to LLM in phase 1


# ── Prompts ───────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are an expert document structure analyst.
Your job is to map heading styles to document hierarchy levels.
If the answer exists as a continuous paragraph, return it fully instead of summarizing.
Always respond with valid JSON and nothing else — no markdown, no explanation."""

_MAPPING_PROMPT_TEMPLATE = """\
Below are sampled headings from a document, each with a unique (font_size, is_bold) style.
Map EVERY unique style combination to exactly one of these hierarchy levels:

  title       – The main document title (appears once, usually first page, largest font)
  chapter     – Top-level major sections  (e.g. "1. Introduction", "Chapter 2")
  subchapter  – Sub-divisions of chapters (e.g. "1.1 Background")
  section     – Fine-grained divisions    (e.g. "1.1.1 Related Work")
  subsection  – Very fine divisions       (e.g. "1.1.1.1 Details")
  ignore      – Page numbers, running headers/footers, figure captions, noise

Rules:
- Larger font_size → higher in the hierarchy.
- is_bold=true at a given size usually means it is a heading, not body text.
- If a style appears only on the first page with the largest font, it is likely "title".
- Short ALL-CAPS text with large font is likely "chapter".
- Running page headers/footers (repeated short text near page edges) → "ignore".

Sampled headings:
{headings_json}

Respond with a JSON object where each key is "font_size|is_bold" and the value is the level:
{{
  "18.0|true":  "chapter",
  "14.0|true":  "subchapter",
  "12.0|false": "section",
  ...
}}"""

_TITLE_PROMPT_TEMPLATE = """\
Below are the headings from the FIRST page of a document.
Identify the single most likely document title (the main heading of the entire document).

Headings (page 1):
{headings_json}

Respond with JSON only:
{{"title": "<exact text of the title heading>"}}

If no clear title exists, respond:
{{"title": null}}"""


class OllamaAnalyzer:
    """Wraps Ollama HTTP API for document hierarchy analysis."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str = DEFAULT_HOST,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self._available: bool | None = None  # cached health check result
        self._client = OllamaClient(host=host, text_model=model, timeout=timeout)

    # ── Public API ─────────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Return True if Ollama is reachable and the model is loaded."""
        if self._available is not None:
            return self._available
        if not self._client.health_check():
            warnings.warn(f"Ollama not reachable at {self.host}")
            self._available = False
            return False
        if not self._client.is_model_available(self.model):
            warnings.warn(
                f"Ollama is running but model '{self.model}' was not found. "
                f"Run: ollama pull {self.model}"
            )
            self._available = False
            return False
        self._available = True
        return True

    def build_style_mapping(self, all_headings: list[dict]) -> dict[str, str]:
        """Ask Ollama to map (font_size, is_bold) styles to semantic levels.

        Args:
            all_headings: Full heading list from extract_all_headings().

        Returns:
            Dict mapping "font_size|is_bold" → level string.
            Falls back to rule-based mapping on LLM failure.
        """
        sample = _sample_headings(all_headings, MAX_SAMPLE_HEADINGS)
        prompt = _MAPPING_PROMPT_TEMPLATE.format(
            headings_json=json.dumps(sample, indent=2, ensure_ascii=False)
        )
        raw = self._chat(prompt)
        mapping = _parse_json_dict(raw)
        if mapping:
            return mapping

        warnings.warn("LLM style mapping failed — falling back to rule-based mapping.")
        return _rule_based_mapping(all_headings)

    def detect_title(self, all_headings: list[dict]) -> str | None:
        """Ask Ollama to identify the document title from first-page headings.

        Returns:
            Title text, or None if not found / LLM unavailable.
        """
        first_page_headings = [h for h in all_headings if h["page_number"] == 1]
        if not first_page_headings:
            return None

        prompt = _TITLE_PROMPT_TEMPLATE.format(
            headings_json=json.dumps(first_page_headings, indent=2, ensure_ascii=False)
        )
        raw = self._chat(prompt)
        parsed = _parse_json_dict(raw)
        if parsed and parsed.get("title"):
            return str(parsed["title"]).strip() or None
        return None

    # ── Private helpers ────────────────────────────────────────────────────────

    def _chat(self, user_message: str) -> str:
        """Send a chat message to Ollama via the shared client. JSON-mode."""
        if not self.is_available():
            return ""
        return self._client.generate(
            system=_SYSTEM_PROMPT,
            user=user_message,
            model=self.model,
            json_mode=True,
            temperature=0.0,
            timeout=self.timeout,
        )


# ── Module-level helpers ───────────────────────────────────────────────────────

def _sample_headings(headings: list[dict], max_count: int) -> list[dict]:
    """Return a diverse sample: first-page headings + unique font styles."""
    first_page = [h for h in headings if h["page_number"] == 1]

    # Collect one representative per unique (font_size, is_bold) combo.
    seen_styles: set[str] = set()
    style_reps: list[dict] = []
    for h in headings:
        key = f"{h['font_size']}|{h['is_bold']}"
        if key not in seen_styles:
            seen_styles.add(key)
            style_reps.append(h)

    combined = {h["text"]: h for h in (first_page + style_reps)}.values()
    return list(combined)[:max_count]


def _parse_json_dict(text: str) -> dict | None:
    """Extract the first JSON object from *text*, tolerating markdown fences."""
    if not text:
        return None
    # Strip markdown code fences if present.
    text = re.sub(r"```(?:json)?", "", text).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        # Try to extract first {...} block.
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group())
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                pass
    return None


def _rule_based_mapping(headings: list[dict]) -> dict[str, str]:
    """Classify headings purely by Step-1 heading level (1/2/3) as fallback.

    level 1 (H1) → chapter
    level 2 (H2) → subchapter
    level 3 (H3) → section
    """
    mapping: dict[str, str] = {}
    level_to_semantic = {1: "chapter", 2: "subchapter", 3: "section"}
    for h in headings:
        key = f"{h['font_size']}|{h['is_bold']}"
        if key not in mapping:
            mapping[key] = level_to_semantic.get(h.get("level", 3), "section")
    return mapping


def apply_style_mapping(
    headings: list[dict],
    style_mapping: dict[str, str],
    title_text: str | None,
) -> list[dict]:
    """Stamp each heading with its resolved semantic ``hierarchy_level``.

    Args:
        headings:      Full heading list.
        style_mapping: Dict from build_style_mapping().
        title_text:    Document title text (gets level "title").

    Returns:
        Same list with ``hierarchy_level`` added to each dict.
    """
    classified: list[dict] = []
    for h in headings:
        key = f"{h['font_size']}|{h['is_bold']}"
        level = style_mapping.get(key, "section")

        # Override with "title" when the LLM identified this text as the title.
        if title_text and h["text"].strip() == title_text.strip():
            level = "title"

        # Drop "ignore" headings entirely.
        if level == "ignore":
            continue

        classified.append({**h, "hierarchy_level": level})

    return classified
