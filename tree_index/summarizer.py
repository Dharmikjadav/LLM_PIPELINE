"""
Section summary generation via Ollama.

Strategy
────────
For each IndexNode we build a context string from:
  1. The node's title (heading text).
  2. The node's text_snippet (already captured from the PDF page).
  3. Optionally, full raw_text of pages in [start_page, end_page] — capped
     at MAX_CONTEXT_CHARS so the prompt stays reasonable.

Then we ask Ollama for a 1–2 sentence summary.

Fallback
────────
If Ollama is unavailable, we truncate the text_snippet to FALLBACK_SNIPPET_LEN
characters.  The pipeline never blocks.

Performance note
────────────────
For documents with hundreds of sections, calling Ollama per-node is slow.
Use --no-summary to skip LLM summarisation entirely (snippets used instead).
"""

from __future__ import annotations

import json
import re
import warnings

from lib.ollama_client import OllamaClient

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_TIMEOUT = 60
MAX_CONTEXT_CHARS = 1500   # chars of page text sent to LLM
FALLBACK_SNIPPET_LEN = 250 # chars used as summary when LLM unavailable

_SYSTEM_PROMPT = (
    "You are a precise document summariser. "
    "Respond with only the summary — no preamble, no labels."
)

_USER_TEMPLATE = """\
Section title: {title}

Content:
{content}

Write a 1–2 sentence factual summary of this section."""


class Summarizer:
    """Generate per-node summaries using Ollama."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str = DEFAULT_HOST,
        timeout: int = DEFAULT_TIMEOUT,
        enabled: bool = True,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.enabled = enabled
        self._available: bool | None = None
        self._client = OllamaClient(host=host, text_model=model, timeout=timeout)

    def is_available(self) -> bool:
        if not self.enabled:
            return False
        if self._available is not None:
            return self._available
        if not self._client.health_check():
            warnings.warn(f"Summarizer: Ollama not reachable at {self.host}. Using snippets.")
            self._available = False
            return False
        if not self._client.is_model_available(self.model):
            warnings.warn(
                f"Summarizer: model '{self.model}' not found. Using text snippets."
            )
            self._available = False
            return False
        self._available = True
        return True

    def summarize(
        self,
        title: str,
        text_snippet: str,
        page_texts: dict[int, str],
        start_page: int,
        end_page: int,
    ) -> str:
        """Generate or fallback to a summary string for one node.

        Args:
            title:        Heading text of the section.
            text_snippet: Short snippet stored in Step-2 hierarchy node.
            page_texts:   Dict[page_number → raw_text] from Step-1 output.
            start_page:   First page of this section.
            end_page:     Last page of this section.

        Returns:
            Summary string (1-2 sentences or truncated snippet).
        """
        if not self.is_available():
            return _make_snippet_summary(text_snippet)

        content = _build_context(text_snippet, page_texts, start_page, end_page)
        if not content.strip():
            return title  # nothing to summarise

        prompt = _USER_TEMPLATE.format(title=title, content=content)
        reply = self._call_ollama(prompt)
        return reply.strip() or _make_snippet_summary(text_snippet)

    def _call_ollama(self, user_message: str) -> str:
        return self._client.generate(
            system=_SYSTEM_PROMPT,
            user=user_message,
            model=self.model,
            temperature=0.2,
            timeout=self.timeout,
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_context(
    snippet: str,
    page_texts: dict[int, str],
    start_page: int,
    end_page: int,
) -> str:
    """Assemble context text from the snippet + full page text, capped at MAX_CONTEXT_CHARS."""
    parts: list[str] = []
    remaining = MAX_CONTEXT_CHARS

    if snippet:
        parts.append(snippet[:remaining])
        remaining -= len(snippet)

    if remaining > 50:
        for pnum in range(start_page, min(end_page + 1, start_page + 5)):
            page_text = page_texts.get(pnum, "")
            if page_text and page_text not in parts[0] if parts else True:
                chunk = page_text[:remaining]
                parts.append(chunk)
                remaining -= len(chunk)
            if remaining <= 0:
                break

    return "\n".join(parts)


def _make_snippet_summary(snippet: str) -> str:
    """Return a clean truncated snippet as a fallback summary."""
    if not snippet:
        return ""
    clean = " ".join(snippet.split())
    return clean[:FALLBACK_SNIPPET_LEN] + ("…" if len(clean) > FALLBACK_SNIPPET_LEN else "")
