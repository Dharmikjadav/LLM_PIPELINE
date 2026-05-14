"""
Lightweight Ollama pre-flight check for ``query.py`` and ``run_pipeline.py``.

Why
───
The pipeline silently degrades to scorer-only retrieval and "Not found in
document." answers when Ollama is unreachable or the requested model is
not pulled. The user only finds out 30 minutes into a run, after waiting
for parsing + table extraction to complete.

This module fails fast: one HTTP call to ``/api/tags`` (5 s timeout),
one membership check per requested model. On failure it returns a
human-readable message; the caller prints it and exits 1.

Skipping
────────
Both ``query.py`` and ``run_pipeline.py`` accept ``--skip-preflight``
for cases where the user really wants to run an Ollama-free path
(e.g. ``run_pipeline.py --no-vision --no-tree-summary --no-kpis``).
"""

from __future__ import annotations

from lib.ollama_client import OllamaClient


def preflight_check(
    host: str,
    required_models: list[str],
    *,
    optional_models: list[str] | None = None,
) -> tuple[bool, str]:
    """Verify Ollama is up and the required models are pulled.

    Args:
        host:             Ollama URL (e.g. ``http://localhost:11434``).
        required_models:  Models that MUST be present. Any missing → fail.
        optional_models:  Models that SHOULD be present but won't fail. The
                          message lists them so the user can pull if needed.

    Returns:
        ``(ready, message)``. ``ready`` is ``True`` only when the server
        responded AND every required model is installed. ``message`` is
        a one-or-two-line string suitable for stderr.
    """
    client = OllamaClient(host=host)

    if not client.health_check(refresh=True):
        return (
            False,
            f"[preflight] Ollama is not reachable at {host}.\n"
            f"  Start it: `ollama serve` (or set OLLAMA_API_BASE).\n"
            f"  Skip this check: pass --skip-preflight (only safe for "
            f"non-LLM stages like --no-vision --no-tree-summary --no-kpis).",
        )

    missing: list[str] = []
    for model in required_models:
        if model and not client.is_model_available(model):
            missing.append(model)

    if missing:
        pulls = "  ".join(f"ollama pull {m}" for m in missing)
        return (
            False,
            f"[preflight] Required Ollama model(s) not pulled: {', '.join(missing)}.\n"
            f"  Pull: {pulls}\n"
            f"  Skip this check: pass --skip-preflight.",
        )

    notes: list[str] = []
    for model in optional_models or []:
        if model and not client.is_model_available(model):
            notes.append(model)
    if notes:
        return (
            True,
            f"[preflight] Optional model(s) not pulled: {', '.join(notes)}. "
            f"Some features (e.g. vision, alt QA model) will fall back.",
        )

    return True, ""
