"""
LLM-based tree navigation reasoner.

Calls Ollama to make navigation decisions at key points:
  1. select_nodes()   — from a list of candidates, which to explore?
  2. select_children() — from children of a node, which to enter?
  3. generate_reason() — explain why selected nodes answer the query.

Max 3 LLM calls per search, regardless of tree depth.
Falls back to scorer-only results if Ollama is unavailable.
"""

from __future__ import annotations

import warnings

import requests

from lib.json_repair import extract_json
from tree_search.models.search_node import SearchNode
from tree_search.prompts.templates import (
    get_child_select_prompt,
    get_reason_prompt,
    get_select_prompt,
)

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_TIMEOUT = 90        # 7B+ default. CPU first-inference of qwen3.5:9b is 25-90s;
                            # 20s timed out before the model produced output, silently
                            # degrading every query to scorer-only.
MAX_NODES_IN_PROMPT = 20    # cap candidates sent to LLM (avoid context overflow)

# 3B-or-smaller model markers — used by recommended_timeout to pick a
# tighter timeout where cold-load is faster.
_SMALL_MODEL_MARKERS = (
    ":3b", ":1b", ":1.5b", ":0.5b",
    "phi3", "phi-3", "tinyllama", "gemma:2b",
)


def recommended_timeout(model: str | None) -> int:
    """Return a model-aware timeout in seconds.

    3B-or-smaller models fit in 4K context and first-inference cold-load
    finishes in 15-45 s; 60 s is plenty.
    7B+ models can take 60-90 s for cold-load on CPU; use 90 s.
    """
    if not model:
        return DEFAULT_TIMEOUT
    name = model.lower()
    if any(m in name for m in _SMALL_MODEL_MARKERS):
        return 60
    return DEFAULT_TIMEOUT


class LLMReasoner:
    """Wraps Ollama /api/chat for tree navigation reasoning."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str = DEFAULT_HOST,
        timeout: int | None = None,
        enabled: bool = True,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        # Apply model-aware default when caller didn't override.
        self.timeout = timeout if timeout is not None else recommended_timeout(model)
        self.enabled = enabled
        self._available: bool | None = None
        self.call_count = 0

    def is_available(self) -> bool:
        if not self.enabled:
            return False
        if self._available is not None:
            return self._available
        try:
            resp = requests.get(f"{self.host}/api/tags", timeout=5)
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            self._available = any(self.model in m for m in models)
            if not self._available:
                warnings.warn(
                    f"TreeSearch LLM: model '{self.model}' not found. "
                    f"Using scorer-only mode."
                )
        except Exception as exc:
            warnings.warn(f"TreeSearch LLM: Ollama not reachable — {exc}. Using scorer-only.")
            self._available = False
        return self._available

    # ── Public navigation API ──────────────────────────────────────────────────

    def select_nodes(
        self,
        candidates: list[SearchNode],
        intent: dict,
        max_select: int = 3,
    ) -> tuple[list[SearchNode], str]:
        """Ask LLM which candidate nodes to explore.

        Returns:
            (selected_nodes, reasoning_text)
        """
        if not self.is_available() or not candidates:
            # Fallback: return top-scoring nodes.
            top = sorted(candidates, key=lambda n: n.score, reverse=True)[:max_select]
            return top, "Selected by relevance score (LLM unavailable)."

        node_dicts = [
            {
                "node_id": n.node_id,
                "title":   n.title,
                "summary": n.summary[:150],
                "level":   n.level,
                "start_page": n.start_page,
                "end_page":   n.end_page,
                "pre_score":  round(n.score, 3),
            }
            for n in candidates[:MAX_NODES_IN_PROMPT]
        ]

        system, user = get_select_prompt(
            model=self.model,
            query=intent.get("original_query", intent.get("normalized_query", "")),
            intent=intent,
            nodes=node_dicts,
            max_select=max_select,
        )

        raw = self._chat(system, user)
        result = _parse_json(raw)
        self.call_count += 1

        if result and "selected_ids" in result:
            selected_ids = set(str(i) for i in result["selected_ids"])
            selected = [n for n in candidates if n.node_id in selected_ids]
            # Fallback to top scorers if LLM returned unknown IDs.
            if not selected:
                selected = sorted(candidates, key=lambda n: n.score, reverse=True)[:max_select]
            reasoning = result.get("reasoning", "")
            return selected, reasoning

        # Parse failed — use top scorers.
        top = sorted(candidates, key=lambda n: n.score, reverse=True)[:max_select]
        return top, "Selected by relevance score (LLM parse failed)."

    def select_children(
        self,
        parent: SearchNode,
        intent: dict,
        max_select: int = 3,
    ) -> tuple[list[SearchNode], str]:
        """Ask LLM which children of *parent* to recurse into."""
        if not parent.children:
            return [], ""

        if not self.is_available():
            scored = sorted(parent.children, key=lambda n: n.score, reverse=True)
            return scored[:max_select], "Children selected by score."

        children_dicts = [
            {
                "node_id": c.node_id,
                "title":   c.title,
                "summary": c.summary[:120],
                "pre_score": round(c.score, 3),
            }
            for c in parent.children[:MAX_NODES_IN_PROMPT]
        ]

        system, user = get_child_select_prompt(
            model=self.model,
            query=intent.get("original_query", ""),
            parent_title=parent.title,
            children=children_dicts,
            max_select=max_select,
        )

        raw = self._chat(system, user)
        result = _parse_json(raw)
        self.call_count += 1

        if result and "selected_ids" in result:
            selected_ids = set(str(i) for i in result["selected_ids"])
            selected = [c for c in parent.children if c.node_id in selected_ids]
            if not selected:
                selected = sorted(parent.children, key=lambda n: n.score, reverse=True)[:max_select]
            return selected, result.get("reasoning", "")

        return sorted(parent.children, key=lambda n: n.score, reverse=True)[:max_select], ""

    def generate_reasoning(
        self,
        selected: list[SearchNode],
        intent: dict,
        search_path: list[str],
    ) -> str:
        """Return a rule-based explanation for the selected nodes.

        The LLM reasoning call is intentionally skipped here — it is cosmetic
        only and does not affect answer quality, but costs one full LLM round-
        trip (~20-90s). Rule-based output is always fast and clear enough.
        """
        return _rule_based_reasoning(selected, intent, search_path)

    # ── Private ────────────────────────────────────────────────────────────────

    def _chat(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
        }
        try:
            resp = requests.post(
                f"{self.host}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json().get("message", {}).get("content", "")
        except Exception as exc:
            warnings.warn(f"TreeSearch LLM call failed: {exc}")
            return ""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_json(text: str) -> dict | None:
    """Tolerant JSON extraction.

    Delegates to ``lib.json_repair.extract_json`` which handles trailing
    commas, smart quotes, Python literals, comments, missing commas, and
    truncated streams. Local 3B/7B models emit malformations frequently
    enough that a basic ``json.loads`` drops 5-15% of valid responses.
    """
    obj = extract_json(text)
    return obj if isinstance(obj, dict) else None


def _rule_based_reasoning(
    nodes: list[SearchNode],
    intent: dict,
    path: list[str],
) -> str:
    titles = ", ".join(f'"{n.title}"' for n in nodes[:3])
    query = intent.get("original_query", "the query")
    path_str = " → ".join(path) if path else "document tree"
    return (
        f'The answer to "{query}" is most likely found in {titles}. '
        f"Retrieved via path: {path_str}."
    )
