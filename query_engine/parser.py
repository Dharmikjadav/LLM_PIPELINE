"""
OllamaQueryParser — sends the query to Ollama and parses the JSON response.

Responsibilities:
  1. Health-check Ollama (cached per instance).
  2. Select the right prompt template for the loaded model.
  3. POST to /api/chat with format="json" for guaranteed JSON output.
  4. Parse and validate the response dict.
  5. Backfill any missing/invalid fields with rule-based fallbacks.
  6. Return a clean, schema-compliant dict (or None on hard failure).
"""

from __future__ import annotations

import time
import warnings
from typing import Any

from lib.json_repair import extract_json
from lib.ollama_client import OllamaClient
from query_engine.models.query_intent import INTENT_TYPES, ANSWER_TYPES
from query_engine.prompts.templates import build_user_prompt, get_template

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_TIMEOUT = 60        # was 25 — CPU first-inference of 7B models often exceeds
                            # 25s, silently dropping LLM intent and forcing rule-based
                            # fallback. 60s matches qa_engine and tree_search behaviour.


class OllamaQueryParser:
    """Wraps the Ollama /api/chat endpoint for query intent analysis.

    Migrated to delegate HTTP work to ``lib.ollama_client.OllamaClient``;
    the public API (``is_available``, ``parse``) is unchanged.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str = DEFAULT_HOST,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self._available: bool | None = None
        self._client = OllamaClient(host=host, text_model=model, timeout=timeout)

    # ── Public API ─────────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Return True if Ollama is running and the model is loaded."""
        if self._available is not None:
            return self._available
        if not self._client.health_check():
            warnings.warn(f"QueryParser: Ollama not reachable at {self.host}")
            self._available = False
            return False
        if not self._client.is_model_available(self.model):
            warnings.warn(
                f"QueryParser: model '{self.model}' not found. "
                f"Run: ollama pull {self.model}"
            )
            self._available = False
            return False
        self._available = True
        return True

    def parse(
        self,
        query: str,
        intent_hint: str,
        entity_hints: dict,
        keyword_hints: list[str],
    ) -> dict[str, Any] | None:
        """Call Ollama and return a validated intent dict.

        Args:
            query:         Normalized query string.
            intent_hint:   Rule-based intent label (pre-fill hint).
            entity_hints:  Rule-based entities dict (pre-fill hint).
            keyword_hints: Rule-based keywords list (pre-fill hint).

        Returns:
            Validated dict matching the QueryIntent schema, or None on failure.
        """
        if not self.is_available():
            return None

        system_prompt, user_template = get_template(self.model)
        user_prompt = build_user_prompt(
            template=user_template,
            query=query,
            intent_hint=intent_hint,
            entity_hints=entity_hints,
            keyword_hints=keyword_hints,
        )

        t0 = time.perf_counter()
        raw_text = self._chat(system_prompt, user_prompt)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        if not raw_text:
            return None

        parsed = _parse_json(raw_text)
        if parsed is None:
            warnings.warn(f"QueryParser: could not parse LLM response as JSON.")
            return None

        validated = _validate_and_fill(
            raw=parsed,
            fallback_intent=intent_hint,
            fallback_entities=entity_hints,
            fallback_keywords=keyword_hints,
        )
        validated["_latency_ms"] = latency_ms
        return validated

    # ── Private ────────────────────────────────────────────────────────────────

    def _chat(self, system: str, user: str) -> str:
        """Two-message chat in JSON-mode via the shared OllamaClient."""
        return self._client.generate(
            system=system,
            user=user,
            model=self.model,
            json_mode=True,
            temperature=0.1,
            timeout=self.timeout,
            extra_options={"top_p": 0.9},
        )


# ── JSON parsing helpers ───────────────────────────────────────────────────────

def _parse_json(text: str) -> dict | None:
    """Extract a JSON object from an LLM response.

    Delegates to ``lib.json_repair.extract_json`` which handles trailing
    commas, smart quotes, Python literals, mid-stream truncation, and the
    other malformations that small local models produce; the previous
    basic ``json.loads + regex`` parser silently dropped 5-15% of valid
    responses, all of which fell back to rule-based extraction.
    """
    obj = extract_json(text)
    return obj if isinstance(obj, dict) else None


def _validate_and_fill(
    raw: dict,
    fallback_intent: str,
    fallback_entities: dict,
    fallback_keywords: list[str],
) -> dict:
    """Enforce schema correctness and backfill missing/invalid fields."""
    out: dict[str, Any] = {}

    # main_topic — must be a non-empty string.
    out["main_topic"] = str(raw.get("main_topic", "")).strip() or "general"

    # intent — must be one of the allowed values.
    intent = str(raw.get("intent", "")).strip().lower().replace(" ", "_")
    out["intent"] = intent if intent in INTENT_TYPES else fallback_intent

    # entities — merge LLM entities over rule-based fallback.
    raw_ent = raw.get("entities", {})
    entity_keys = ["regions", "companies", "products", "years",
                   "currencies", "departments", "metrics"]
    out["entities"] = {}
    for key in entity_keys:
        llm_vals = raw_ent.get(key, [])
        fallback_vals = fallback_entities.get(key, [])
        merged = _merge_lists(llm_vals, fallback_vals)
        out["entities"][key] = merged

    # likely_sections — list of strings, 3-5 items.
    sections = raw.get("likely_sections", [])
    out["likely_sections"] = [str(s) for s in sections if s][:5] or []

    # keywords — list of strings, 3-8 items.
    keywords = raw.get("keywords", fallback_keywords)
    out["keywords"] = [str(k) for k in keywords if k][:8] or fallback_keywords

    # Boolean fields.
    out["requires_table_data"] = bool(raw.get("requires_table_data", False))
    out["requires_comparison"] = bool(raw.get("requires_comparison", False))

    # answer_type — must be one of the allowed values.
    atype = str(raw.get("answer_type", "")).strip().lower().replace(" ", "_")
    out["answer_type"] = atype if atype in ANSWER_TYPES else "text_explanation"

    # confidence — float clamped to [0.0, 1.0].
    try:
        conf = float(raw.get("confidence", 0.75))
        out["confidence"] = max(0.0, min(1.0, conf))
    except (TypeError, ValueError):
        out["confidence"] = 0.75

    return out


def _merge_lists(llm: list, fallback: list) -> list[str]:
    """Return LLM values, supplemented by fallback values not already present."""
    seen: set[str] = set()
    result: list[str] = []
    for item in list(llm) + list(fallback):
        key = str(item).strip().lower()
        if key and key not in seen:
            seen.add(key)
            result.append(str(item).strip())
    return result
