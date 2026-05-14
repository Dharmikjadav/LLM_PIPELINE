"""
Ollama HTTP client for the Final QA Engine.

Thin shim over ``lib.ollama_client.OllamaClient`` — preserves the legacy
``OllamaQAClient`` surface (``is_available``, ``warmup``, ``generate``,
``stream``) so existing callers in ``qa_engine.engine`` and
``qa_engine.planner`` don't have to change, while routing the actual
HTTP work through the project's single source-of-truth client.

What stays QA-specific
──────────────────────
- ``warmup()`` uses ``/api/generate`` with ``num_predict=1`` to force the
  model into Ollama's GPU memory before the first user-visible request.
  This is QA-only because indexing stages don't have the same first-call
  latency concern.
- Anti-hallucination knobs (``temperature=0.2``, ``top_p=0.9``,
  ``num_predict=MAX_ANSWER_TOKENS``) come from ``qa_engine.config`` and
  pass through to the unified client's per-request ``extra_options``.
"""

from __future__ import annotations

import warnings
from collections.abc import Generator

import requests

from lib.ollama_client import OllamaClient
from qa_engine import config


class OllamaQAClient:
    """QA-flavoured wrapper around ``lib.ollama_client.OllamaClient``."""

    def __init__(
        self,
        model: str = config.OLLAMA_MODEL,
        host: str = config.OLLAMA_HOST,
        timeout: int = config.OLLAMA_TIMEOUT,
        temperature: float = config.TEMPERATURE,
    ) -> None:
        self.model       = model
        self.host        = host.rstrip("/")
        self.timeout     = timeout
        self.temperature = temperature
        self._client = OllamaClient(host=self.host, text_model=model, timeout=timeout)
        self._available: bool | None = None

    # ── Availability ───────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Return True if Ollama is running and ``self.model`` is installed."""
        if self._available is not None:
            return self._available
        if not self._client.health_check():
            self._available = False
            return False
        self._available = self._client.is_model_available(self.model)
        return self._available

    # ── Warm-up ────────────────────────────────────────────────────────────────

    def warmup(self, timeout: int = 180) -> None:
        """Pre-load the model into Ollama so the first real call is fast.

        Best-effort: any error is swallowed. The cold-load cost (often 90-150 s
        on CPU for phi3 and similar 3-4B models) moves out of the first
        user-visible timeout window into this construction-time call.
        """
        try:
            requests.post(
                f"{self.host}/api/generate",
                json={
                    "model":   self.model,
                    "prompt":  "ok",
                    "stream":  False,
                    "options": {"num_predict": 1},
                },
                timeout=timeout,
            )
        except Exception:
            pass

    # ── Non-streaming generation ───────────────────────────────────────────────

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Send a prompt to Ollama and return the complete response.

        Returns "" on permanent failure (timeout / connection refused /
        500).
        """
        try:
            return self._client.generate(
                system=system_prompt,
                user=user_prompt,
                model=self.model,
                temperature=self.temperature,
                timeout=self.timeout,
                extra_options={
                    "top_p":       0.9,
                    "num_predict": config.MAX_ANSWER_TOKENS,
                },
            )
        except Exception as exc:
            warnings.warn(f"[qa_engine] Ollama error: {exc}")
            return ""

    # ── Streaming generation ───────────────────────────────────────────────────

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> Generator[str, None, None]:
        """Stream the model response, yielding text chunks as they arrive.

        On total failure (timeout / connection refused), yields a single
        empty string so callers that .join() chunks see "" rather than
        raising.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        try:
            yielded = False
            for chunk in self._client.stream_chat(
                messages,
                model=self.model,
                temperature=self.temperature,
                timeout=self.timeout,
                extra_options={
                    "top_p":       0.9,
                    "num_predict": config.MAX_ANSWER_TOKENS,
                },
            ):
                yielded = True
                yield chunk
            if not yielded:
                yield ""
        except Exception as exc:
            warnings.warn(f"[qa_engine] Stream error: {exc}")
            yield ""
