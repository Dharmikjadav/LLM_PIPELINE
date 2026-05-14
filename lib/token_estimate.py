"""
Token-budget estimation that doesn't require a tokenizer download.

Why
───
``qa_engine/context/assembler.py`` used to enforce its budget via raw
character count. That over-estimates room for prose (~3.7 chars/token)
and *under*-estimates room for dense numeric tables (~1.5–2.5 chars/token
because the tokenizer splits every digit run). On numeric-heavy financial
tables the LLM context regularly overshot Ollama's 4K window.

This module gives a per-content-type estimate. If ``tiktoken`` is
installed locally, we use ``cl100k_base`` (offline, ships with the wheel).
Otherwise we use a heuristic char-rate per content type.
"""

from __future__ import annotations

# Char-per-token heuristics, conservative (under-estimating chars/token →
# over-estimating tokens → tighter budget). Tuned against measured
# llama3.2 / qwen2.5 outputs on financial documents.
_RATES_CHARS_PER_TOKEN: dict[str, float] = {
    "text":     3.7,    # English prose
    "table":    2.3,    # markdown table with numbers + pipes
    "json":     3.0,    # JSON schema / dict-style content
    "code":     3.2,    # generic code-like content
    "ocr":      3.5,    # OCR output, slightly noisier than prose
}


# Lazy-loaded tiktoken encoder. None when the library isn't installed.
_TIKTOKEN_ENCODER = None
_TIKTOKEN_TRIED = False


def _try_load_tiktoken():
    """Import tiktoken once; return its cl100k_base encoder or None."""
    global _TIKTOKEN_ENCODER, _TIKTOKEN_TRIED
    if _TIKTOKEN_TRIED:
        return _TIKTOKEN_ENCODER
    _TIKTOKEN_TRIED = True
    try:
        import tiktoken  # type: ignore  # noqa: PLC0415
        _TIKTOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
    except Exception:
        _TIKTOKEN_ENCODER = None
    return _TIKTOKEN_ENCODER


def estimate_tokens(text: str, content_type: str = "text") -> int:
    """Best-effort token count for ``text``.

    Args:
        text:         Raw string.
        content_type: ``"text" | "table" | "json" | "code" | "ocr"``. Affects
                      the chars/token rate used in the heuristic fallback.

    Returns:
        Approximate token count, ≥ 1 for any non-empty input.
    """
    if not text:
        return 0
    encoder = _try_load_tiktoken()
    if encoder is not None:
        try:
            return len(encoder.encode(text))
        except Exception:
            pass
    rate = _RATES_CHARS_PER_TOKEN.get(content_type, 3.7)
    return max(1, int(len(text) / rate))


def estimate_tokens_in_table(rows: int, cols: int, avg_cell_chars: int = 8) -> int:
    """Coarse pre-render estimate for table rendering decisions.

    Useful when callers want to *predict* the token cost of a table
    before serializing it. Rough model:
        cell_tokens     = avg_cell_chars / chars_per_token(table)
        per_row_tokens  = (cell_tokens + 1) * cols   # +1 for the pipe + space
        total           = (rows + 1) * per_row_tokens   # +1 for the header
    """
    if rows <= 0 or cols <= 0:
        return 0
    rate = _RATES_CHARS_PER_TOKEN["table"]
    cell_tokens = max(1, int(avg_cell_chars / rate))
    per_row_tokens = (cell_tokens + 1) * cols
    return (rows + 1) * per_row_tokens
