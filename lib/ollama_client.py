"""
Shared Ollama HTTP client used (or to be used) by every module in the pipeline.

Why
───
Today each module rolls its own thin wrapper around ``requests`` to talk to
``localhost:11434``: ``qa_engine/llm/ollama_client.py``,
``vision_engine/vision/ollama_vision.py``, ``tree_index/summarizer.py``,
``hierarchy_detector/llm_analyzer.py``, ``tree_search/llm_reasoner.py``, and
``query_engine/parser.py``. They all do the same five things:

  - probe ``GET /api/tags`` for liveness
  - ``POST /api/chat`` with ``messages``
  - parse ``message.content`` from the JSON response
  - retry / log on failure
  - encode an image to base64 for vision calls

This module collapses all five into one ``OllamaClient``. New code should
import from here. Existing module clients can migrate one at a time without
behaviour change.

Design
──────
- ``host`` defaults to ``OLLAMA_API_BASE`` env var, then ``http://127.0.0.1:11434``.
  We use the loopback IP (not ``localhost``) to skip DNS lookups that fail
  when the machine is offline.
- ``temperature=0.0`` by default — deterministic for routing / extraction.
- ``json_mode=True`` sets Ollama's ``format=json`` for structured output.
- ``ensure_model()`` blocks until the model is pulled — never silently fails.
- ``count_tokens()`` returns a rough character-based estimate
  (``len(text)//4``); we deliberately don't call ``litellm.token_counter``
  because it tries to download tokenizers from HuggingFace.
"""

from __future__ import annotations

import base64
import json
import os
import time
import warnings
from typing import Any, Iterable, Iterator

import requests


DEFAULT_HOST = os.environ.get("OLLAMA_API_BASE", "http://127.0.0.1:11434")
DEFAULT_TEXT_MODEL = "qwen2.5:3b"
DEFAULT_VISION_MODEL = "moondream"


class OllamaClient:
    """Single client that handles text + vision + streaming + retries."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        text_model: str = DEFAULT_TEXT_MODEL,
        vision_model: str = DEFAULT_VISION_MODEL,
        timeout: int = 120,
    ) -> None:
        self.host = host.rstrip("/")
        self.text_model = text_model
        self.vision_model = vision_model
        self.timeout = timeout
        # Cached model list — refreshed only when explicitly invalidated.
        self._models_cache: list[str] | None = None
        # Persistent HTTP session — keep-alive saves ~50 ms/call across the
        # ~600 LLM calls per indexing run. Same wire protocol, only the TCP
        # connection is reused. Falls back gracefully on per-call exceptions.
        self._session = requests.Session()

    # ── Liveness + model management ──────────────────────────────────────────

    def _fetch_tags(self) -> tuple[bool, list[str]]:
        """Single GET /api/tags, returns (alive, model_list)."""
        try:
            r = self._session.get(f"{self.host}/api/tags", timeout=5)
            if r.status_code != 200:
                return False, []
            models = [m["name"] for m in r.json().get("models", [])]
            return True, models
        except Exception:
            return False, []

    def health_check(self, refresh: bool = False) -> bool:
        if refresh or self._models_cache is None:
            alive, models = self._fetch_tags()
            self._models_cache = models if alive else None
            return alive
        return True

    def list_models(self, refresh: bool = False) -> list[str]:
        if refresh or self._models_cache is None:
            self.health_check(refresh=True)
        return list(self._models_cache or [])

    def is_model_available(self, model: str) -> bool:
        """True if `model` (or its bare name) is in the installed list."""
        models = self.list_models()
        if not models:
            return False
        if model in models:
            return True
        bare = model.split(":")[0]
        return any(m == model or m.split(":")[0] == bare for m in models)

    def invalidate_cache(self) -> None:
        """Force the next health_check / list_models call to re-fetch."""
        self._models_cache = None

    def ensure_model(self, model: str, verbose: bool = False) -> bool:
        """Pull `model` if missing. Returns True on success."""
        if self.is_model_available(model):
            return True
        if verbose:
            print(f"[ollama] pulling {model} ...")
        try:
            r = self._session.post(
                f"{self.host}/api/pull",
                json={"name": model, "stream": False},
                timeout=None,
            )
            return r.status_code == 200
        except Exception as exc:
            warnings.warn(f"[ollama] pull {model!r} failed: {exc}")
            return False

    # ── Token estimate (no network) ──────────────────────────────────────────

    @staticmethod
    def count_tokens(text: str) -> int:
        """Rough ~4 chars/token estimate. Zero network. Good enough for chunking."""
        if not text:
            return 0
        return max(1, len(text) // 4)

    # ── Chat completions ─────────────────────────────────────────────────────

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        vision: bool = False,
        image_paths: list[str] | None = None,
        json_mode: bool = False,
        temperature: float = 0.0,
        timeout: int | None = None,
        max_retries: int = 3,
        extra_options: dict[str, Any] | None = None,
    ) -> str:
        """Send a non-streaming chat request and return the assistant reply.

        Args:
            messages:    OpenAI-style messages: ``[{"role": ..., "content": ...}]``.
            model:       Override the configured text/vision model.
            vision:      If True, attach ``image_paths`` (base64) to the LAST
                         user message and send to ``vision_model``.
            image_paths: List of image file paths (used only when vision=True).
            json_mode:   Set Ollama's ``format=json`` for structured output.
            temperature: Sampling temperature.
            timeout:     Per-request seconds (defaults to ``self.timeout``).
            max_retries: Total attempts on connection / 5xx errors.
            extra_options: Additional ``options`` keys merged into the payload
                           (e.g. ``{"top_p": 0.9, "num_predict": 256}``).

        Returns:
            The assistant's reply string. Empty string on permanent failure.
        """
        chosen_model = model or (self.vision_model if vision else self.text_model)
        timeout = timeout if timeout is not None else self.timeout

        if vision:
            if not image_paths:
                raise ValueError("vision=True but image_paths is empty")
            messages = self._attach_images(messages, image_paths)

        options: dict[str, Any] = {"temperature": temperature}
        if extra_options:
            options.update(extra_options)
        payload: dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if json_mode:
            payload["format"] = "json"

        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                r = self._session.post(f"{self.host}/api/chat", json=payload, timeout=timeout)
                if r.status_code != 200:
                    last_err = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                    if attempt < max_retries - 1:
                        time.sleep(1)
                        continue
                    warnings.warn(f"[ollama] chat({chosen_model}) failed: {last_err}")
                    return ""
                return r.json().get("message", {}).get("content", "")
            except requests.Timeout:
                warnings.warn(
                    f"[ollama] chat({chosen_model}) timed out after {timeout}s "
                    f"(attempt {attempt+1}/{max_retries})"
                )
                last_err = TimeoutError(f"timeout after {timeout}s")
            except Exception as exc:
                last_err = exc
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                warnings.warn(f"[ollama] chat({chosen_model}) error: {exc}")
                return ""
        return ""

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        vision: bool = False,
        image_paths: list[str] | None = None,
        temperature: float = 0.0,
        timeout: int | None = None,
        extra_options: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        """Stream the assistant reply chunk by chunk.

        ``extra_options`` is merged into the request's ``options`` block
        (e.g. ``{"top_p": 0.9, "num_predict": 1500}``) — needed so QA
        streaming preserves its anti-hallucination knobs and answer cap.
        """
        chosen_model = model or (self.vision_model if vision else self.text_model)
        timeout = timeout if timeout is not None else self.timeout

        if vision:
            if not image_paths:
                raise ValueError("vision=True but image_paths is empty")
            messages = self._attach_images(messages, image_paths)

        options: dict[str, Any] = {"temperature": temperature}
        if extra_options:
            options.update(extra_options)
        payload = {
            "model": chosen_model,
            "messages": messages,
            "stream": True,
            "options": options,
        }
        try:
            with self._session.post(
                f"{self.host}/api/chat", json=payload, stream=True, timeout=timeout,
            ) as r:
                if r.status_code != 200:
                    warnings.warn(f"[ollama] stream HTTP {r.status_code}")
                    return
                for line in r.iter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    content = (chunk.get("message", {}) or {}).get("content", "")
                    if content:
                        yield content
                    if chunk.get("done"):
                        break
        except Exception as exc:
            warnings.warn(f"[ollama] stream error: {exc}")

    # ── Convenience: system + user one-shot ──────────────────────────────────

    def generate(
        self,
        system: str,
        user: str,
        *,
        model: str | None = None,
        json_mode: bool = False,
        temperature: float = 0.0,
        timeout: int | None = None,
        extra_options: dict[str, Any] | None = None,
    ) -> str:
        """Two-message convenience used by qa_engine-style callers."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        return self.chat(
            messages, model=model, json_mode=json_mode,
            temperature=temperature, timeout=timeout,
            extra_options=extra_options,
        )

    # ── Internal helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _attach_images(
        messages: list[dict[str, Any]],
        image_paths: Iterable[str],
    ) -> list[dict[str, Any]]:
        """Base64-encode each image and attach to the LAST user message."""
        encoded: list[str] = []
        for path in image_paths:
            with open(path, "rb") as fh:
                encoded.append(base64.b64encode(fh.read()).decode("utf-8"))
        # Ollama expects {"role": "user", "content": "...", "images": [b64,...]}
        cloned = [dict(m) for m in messages]
        for m in reversed(cloned):
            if m.get("role") == "user":
                m["images"] = list(encoded)
                break
        else:
            cloned.append({"role": "user", "content": "", "images": list(encoded)})
        return cloned
