"""LLM fallback extractor for sector-aware KPIs (Step 7, Pass B / LLM path).

When does this run
──────────────────
The unified Pass B driver (:mod:`kpi_engine.rule_runner`) tries the
deterministic rule registered for each discovered KPI first. If no
rule is registered, OR the rule returns no rows for a candidate
``(kpi_key, page)``, this module is the fallback. It NEVER overrides a
rule's verdict — rules and the LLM are siblings, never racing.

What the LLM is asked to do
───────────────────────────
A single KPI / page / candidate snippet is presented at a time. The
prompt forces JSON output of the shape::

    {
      "value":       <number>,
      "unit":        "<token>",
      "currency":    "INR" | "USD" | null,
      "period":      "<canonical>",
      "exact_quote": "<verbatim source span>",
      "section":     "<optional>",
      "rationale":   "<optional, one sentence>"
    }

The output is then piped through :func:`kpi_engine.quote_verifier.verify_quote`
against the SAME page text that was supplied to the LLM. Hallucinated
quotes are rejected before the row is constructed.

Caching
───────
Each LLM call is keyed on a SHA256 of ``(model, system_prompt,
user_prompt)`` and stored at
``<cache_dir>/<sha>.json``. Re-runs on the same document with the same
prompts are free.

Confidence
──────────
Successful LLM rows ship at ``0.75`` (below the 0.95 promotion gate
in Step 9), so they always require validator + human review. Rule rows
remain the only auto-published path.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings as _warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kpi_engine.models.kpi import KPIRow
from kpi_engine.normalizer import parse_value
from kpi_engine.period_parser import parse_period
from kpi_engine.quote_verifier import verify_quote
from lib.kpi_templates import KpiTemplate

# Lazy import: lib.ollama_client transitively depends on the requests
# package, but every consumer that doesn't actually use the LLM path
# (e.g. unit tests for the rule layer) shouldn't pay for that import.
_OLLAMA_CLIENT = None


def _get_client(host: str, model: str):
    global _OLLAMA_CLIENT
    if _OLLAMA_CLIENT is None:
        from lib.ollama_client import OllamaClient  # noqa: PLC0415
        _OLLAMA_CLIENT = OllamaClient(host=host, text_model=model)
    return _OLLAMA_CLIENT


# ── Prompt construction ─────────────────────────────────────────────────────


_SYSTEM_PROMPT = """\
You are a financial analyst extracting one KPI value from one page of an Indian biopharma annual report.

Rules (non-negotiable):
1. Reply ONLY with a JSON object — no markdown, no commentary.
2. The "exact_quote" field MUST be copied verbatim from the source page text. \
A single character difference makes the answer invalid.
3. If the KPI is not on the page, return {"value": null, "exact_quote": ""}.
4. Numbers go in plain form, e.g. 1234.56. Use the unit token from the schema.
5. Period uses canonical form: "FY2024", "Q3FY2024", "H1FY2024", "CY2023".
   When the page says "March 31, 2024", emit "FY2024".

Schema:
{
  "value":       <number | null>,
  "unit":        "INR_cr" | "INR_mn" | "percent" | "count" | "days" | "ratio" | "raw",
  "currency":    "INR" | "USD" | null,
  "period":      "<canonical period | null>",
  "exact_quote": "<contiguous substring of the page text, verbatim>",
  "section":     "<optional>",
  "rationale":   "<one short sentence>"
}
"""


def _build_user_prompt(
    *,
    template: KpiTemplate,
    page_text: str,
    candidate_snippet: str,
    candidate_where: str,
) -> str:
    """Constrained prompt: KPI definition, page text, and a single hint."""
    aliases = ", ".join(template.aliases[:8]) if template.aliases else "—"
    return (
        f"KPI to extract: {template.kpi_key}\n"
        f"Label:          {template.label}\n"
        f"Unit:           {template.unit}\n"
        f"Aliases:        {aliases}\n"
        f"\n"
        f"Discovery hint (the kpi was mentioned at this location):\n"
        f"  where:    {candidate_where}\n"
        f"  snippet:  {candidate_snippet}\n"
        f"\n"
        f"Page text:\n"
        f"{page_text}\n"
        f"\n"
        f"Reply with the JSON object."
    )


# ── Cache helpers ───────────────────────────────────────────────────────────


def _cache_key(model: str, system_prompt: str, user_prompt: str) -> str:
    h = hashlib.sha256()
    h.update(model.encode("utf-8"))
    h.update(b"\x00")
    h.update(system_prompt.encode("utf-8"))
    h.update(b"\x00")
    h.update(user_prompt.encode("utf-8"))
    return h.hexdigest()


def _cache_lookup(cache_dir: Path, key: str) -> str | None:
    p = cache_dir / f"{key}.json"
    if not p.is_file():
        return None
    try:
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data.get("response") if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _cache_store(cache_dir: Path, key: str, response: str,
                 *, model: str) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f"{key}.json"
    try:
        with p.open("w", encoding="utf-8") as fh:
            json.dump({"model": model, "response": response}, fh)
    except OSError:
        pass  # best effort — cache miss is harmless


# ── Public API ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class LlmExtractorConfig:
    """Knobs the runner passes through to the LLM extractor."""

    model: str = "qwen2.5:3b"
    host: str = "http://127.0.0.1:11434"
    timeout: int = 60
    cache_dir: str = "kpi_engine/output/llm_cache"
    max_page_text_chars: int = 4000  # truncate very long pages
    confidence: float = 0.75


def extract_kpi_via_llm(
    *,
    template: KpiTemplate,
    candidate: dict[str, Any],
    page_text: str,
    doc_id: str,
    sector: str | None,
    is_consolidated: bool | None,
    cfg: LlmExtractorConfig | None = None,
) -> KPIRow | None:
    """Run the LLM fallback for one ``(kpi, page)`` candidate.

    Returns a :class:`KPIRow` on success (with the quote already
    verified), or ``None`` when the model said "not on this page", the
    JSON failed to parse, or the quote could not be verified.
    """
    cfg = cfg or LlmExtractorConfig()
    if not page_text:
        return None

    truncated_text = (
        page_text if len(page_text) <= cfg.max_page_text_chars
        else page_text[: cfg.max_page_text_chars]
    )

    user_prompt = _build_user_prompt(
        template=template,
        page_text=truncated_text,
        candidate_snippet=str(candidate.get("snippet") or ""),
        candidate_where=str(candidate.get("where") or "text"),
    )

    cache_dir = Path(cfg.cache_dir)
    key = _cache_key(cfg.model, _SYSTEM_PROMPT, user_prompt)
    cached = _cache_lookup(cache_dir, key)

    if cached is not None:
        response = cached
    else:
        client = _get_client(cfg.host, cfg.model)
        response = client.generate(
            system=_SYSTEM_PROMPT,
            user=user_prompt,
            model=cfg.model,
            json_mode=True,
            temperature=0.0,
            timeout=cfg.timeout,
        )
        if response:
            _cache_store(cache_dir, key, response, model=cfg.model)

    if not response or not response.strip():
        return None

    try:
        payload = json.loads(response)
    except json.JSONDecodeError:
        # Some models wrap JSON in ```json``` fences even with
        # format=json. Strip the opening fence line and the trailing
        # ``` line, then retry the parse.
        cleaned = response.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].rstrip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            return None

    if not isinstance(payload, dict):
        return None
    raw_value = payload.get("value")
    if raw_value is None:
        return None  # model said "not on this page"
    quote = str(payload.get("exact_quote") or "")
    if not verify_quote(quote, page_text):
        return None  # hallucinated quote — drop the row.

    # Numeric coercion. If the model returned a unit-bearing string
    # ("₹1,234 crore") accept that too — parse via the same normaliser.
    if isinstance(raw_value, (int, float)):
        value: float | None = float(raw_value)
        unit_str = str(payload.get("unit") or "raw")
        currency = payload.get("currency")
    else:
        value, unit_str, currency = parse_value(str(raw_value))

    period_str = payload.get("period") or candidate.get("period_canonical")
    period = parse_period(str(period_str)) if period_str else None
    year = period["canonical"] if period else (
        str(period_str) if period_str else None
    )
    quarter = period["quarter"] if period else None

    page_num = int(candidate.get("page") or 0) or 1

    return KPIRow(
        doc_id=doc_id,
        page=page_num,
        kpi_name=template.label,
        kpi_canonical=template.kpi_key,
        category="sector_kpi",
        value_raw=str(raw_value),
        value=value,
        unit=unit_str,
        currency=currency,
        source_type="llm",
        confidence=cfg.confidence,
        year=year,
        section=str(payload.get("section") or "") or None,
        context=quote,
        table_id=None,
        period_quarter=quarter,
        is_consolidated=is_consolidated,
        exact_quote=quote,
        path="llm",
        review_status="pending",
        warnings=[],
    )
