"""
Ollama multimodal API client for vision understanding.

Key detail: In Ollama's vision API, images are passed as a list of base64
strings inside the MESSAGE object — NOT as a separate top-level field:

  {"model": "llava", "messages": [{"role": "user",
                                    "content": "...",
                                    "images": ["<base64>"]}],
   "stream": false}

This module handles model availability checking, image encoding, request
dispatch, and raw-response extraction. Parsing is in result_parser.py.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import requests

from vision_engine import config
from vision_engine.utils.image_utils import load_and_encode
from vision_engine.vision.prompts import get_prompt_for_model

# Mirror lib.ollama_client.chat()'s retry policy. A single transient
# timeout used to drop an entire image's analysis to "" (silent
# fallback), dragging chart-query confidence down with no audit trail.
_MAX_RETRIES = 2
_RETRY_BACKOFF_SEC = 1.0


class OllamaVisionClient:
    """HTTP client for Ollama vision (multimodal) models."""

    def __init__(
        self,
        model: str = config.OLLAMA_MODEL,
        host: str = config.OLLAMA_HOST,
        timeout: int = config.OLLAMA_TIMEOUT,
    ) -> None:
        self.model   = model
        self.host    = host.rstrip("/")
        self.timeout = timeout
        self._available: bool | None = None  # cached after first check

    # ── Availability ───────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Return True if Ollama is running and the vision model is loaded."""
        if self._available is not None:
            return self._available

        try:
            resp = requests.get(f"{self.host}/api/tags", timeout=5)
            resp.raise_for_status()
            models_data: list[dict[str, Any]] = resp.json().get("models", [])
            names = [m.get("name", "") for m in models_data]
            # Check if any listed model starts with our model name (handles :tag variants).
            model_base = self.model.split(":")[0]
            self._available = any(
                n == self.model or n.startswith(model_base + ":")
                for n in names
            )
        except Exception:
            self._available = False

        return self._available

    # ── Internal: retrying POST ──────────────────────────────────────────────

    def _post_chat(self, payload: dict[str, Any], context: str = "") -> str:
        """POST to /api/chat with retries on transient errors.

        Returns the assistant content string or "" after all retries fail.
        Mirrors the policy in ``lib.ollama_client.OllamaClient.chat``:
        connection errors and 5xx responses retry with a 1 s backoff;
        timeouts retry too (CPU vision models occasionally stall under
        memory pressure but recover on the next attempt). Hard 4xx errors
        are not retried.
        """
        last_err: str = ""
        for attempt in range(_MAX_RETRIES + 1):
            try:
                resp = requests.post(
                    f"{self.host}/api/chat",
                    json=payload,
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    return resp.json().get("message", {}).get("content", "")
                # 4xx → don't retry; 5xx → retry.
                if 400 <= resp.status_code < 500:
                    last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    break
                last_err = f"HTTP {resp.status_code}"
            except requests.exceptions.Timeout:
                last_err = f"timeout after {self.timeout}s"
            except requests.exceptions.ConnectionError:
                last_err = f"cannot reach Ollama at {self.host}"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            if attempt < _MAX_RETRIES:
                time.sleep(_RETRY_BACKOFF_SEC)

        warnings.warn(
            f"[vision] {context} failed after {_MAX_RETRIES + 1} attempts: {last_err}"
        )
        return ""

    # ── Image Analysis ─────────────────────────────────────────────────────────

    def analyze_image(
        self,
        image_path: str,
        visual_hint: str = "",
        ocr_text: str = "",
    ) -> str:
        """Send an image to the Ollama vision model and return the raw response.

        Args:
            image_path:  Absolute path to a PNG/JPEG image.
            visual_hint: One-sentence type hint (from visual_detector).
            ocr_text:    OCR text from the image (used as context in prompt).

        Returns:
            Raw response string from the model (unparsed).
            Returns "" on any failure (caller falls back to OCR-only mode).
        """
        try:
            base64_img = load_and_encode(image_path, config.MAX_IMAGE_DIM)
        except Exception as exc:
            warnings.warn(f"[vision] failed to encode {image_path}: {exc}")
            return ""

        system_prompt, user_prompt = get_prompt_for_model(
            self.model, visual_hint, ocr_text
        )

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({
            "role":    "user",
            "content": user_prompt,
            "images":  [base64_img],
        })

        payload: dict[str, Any] = {
            "model":      self.model,
            "messages":   messages,
            "stream":     False,
            "keep_alive": config.OLLAMA_KEEP_ALIVE,
            "format": "json",
            "options": {
                "temperature": 0.0,
                "num_predict": config.OLLAMA_NUM_PREDICT,
            },
        }

        return self._post_chat(payload, context=f"analyze_image({image_path})")

    def call_vision(
        self,
        image_path: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Send an image with explicit system+user prompts to the vision model.

        Used by the page-render pipeline where callers build their own prompt.

        Returns:
            Raw response string or "" on failure.
        """
        try:
            base64_img = load_and_encode(image_path, config.MAX_IMAGE_DIM)
        except Exception as exc:
            warnings.warn(f"[vision] failed to encode {image_path}: {exc}")
            return ""

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({
            "role":    "user",
            "content": user_prompt,
            "images":  [base64_img],
        })

        payload: dict[str, Any] = {
            "model":      self.model,
            "messages":   messages,
            "stream":     False,
            "keep_alive": config.OLLAMA_KEEP_ALIVE,
            "format": "json",
            "options": {
                "temperature": 0.0,
                "num_predict": config.OLLAMA_NUM_PREDICT,
            },
        }

        return self._post_chat(payload, context=f"call_vision({image_path})")

    def ask_about_image(
        self,
        image_path: str,
        question: str,
    ) -> str:
        """Ask a specific natural-language question about an image.

        Args:
            image_path: Path to the image file.
            question:   Free-form question (e.g. "Which region had highest growth?").

        Returns:
            Raw model response string.
        """
        from vision_engine.vision.prompts import get_followup_prompt  # noqa: PLC0415

        try:
            base64_img = load_and_encode(image_path, config.MAX_IMAGE_DIM)
        except Exception as exc:
            warnings.warn(f"[vision] failed to encode {image_path}: {exc}")
            return ""

        prompt = get_followup_prompt(question)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{
                "role":    "user",
                "content": prompt,
                "images":  [base64_img],
            }],
            "stream":     False,
            "keep_alive": config.OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": 0.2,
                "num_predict": config.OLLAMA_NUM_PREDICT,
            },
        }

        return self._post_chat(payload, context=f"ask_about_image({image_path})")
