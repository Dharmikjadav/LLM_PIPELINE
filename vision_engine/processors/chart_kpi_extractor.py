"""Vision-based KPI extractor for chart pages (Step 11).

When a sector KPI is published as a chart with no accompanying table
or prose row (e.g. a donut chart in the chairman's letter), text-only
extraction can't recover the number. This module asks moondream to
read the chart and return a structured JSON answer; the answer is
piped through the same :func:`kpi_engine.quote_verifier.verify_quote`
discipline as the text LLM fallback (Step 7).

How it differs from the text LLM extractor
──────────────────────────────────────────
* **Input** is a rendered PDF page (PNG) plus a page-text snippet that
  serves as the verification surface.
* **Default confidence** is lower (``0.65`` with verified caption,
  ``0.50`` without) because vision models read chart legends less
  reliably than text models read prose. Combined with ``path="vision"``
  this guarantees the row stays ``pending`` (the promotion gate in
  Step 9 only auto-publishes ``path == "rule" AND confidence ≥ 0.95``).
* **No-caption fallback.** Charts that have zero surrounding text
  cannot be quote-verified; rather than dropping the row outright, we
  emit it with ``warnings=["no_quote"]`` so the row reaches a human
  reviewer. Hallucinated quotes (verifier failure on real text)
  ARE dropped — same hard contract as the text path.

Cache
─────
SHA-256 keyed on ``(model, system_prompt, user_prompt, image_bytes)``.
Re-running on the same chart with the same prompt is free.

Usage
─────
The module exposes ``extract_kpi_via_chart()`` for one (template,
image, page) candidate. The thin batch driver in
:mod:`vision_engine.run_chart_kpi` walks every rendered chart page
and tries every sector-template KPI against it; it shares the same
cache so re-runs only call the model on prompts not seen before.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kpi_engine.models.kpi import KPIRow
from kpi_engine.normalizer import parse_value
from kpi_engine.period_parser import parse_period
from kpi_engine.quote_verifier import verify_quote
from lib.kpi_templates import KpiTemplate

# Lazy import — vision client transitively depends on requests / fitz.
_VISION_CLIENT = None


def _get_client(host: str, model: str, timeout: int):
    global _VISION_CLIENT
    if _VISION_CLIENT is None:
        from vision_engine.vision.ollama_vision import OllamaVisionClient  # noqa: PLC0415
        _VISION_CLIENT = OllamaVisionClient(host=host, model=model, timeout=timeout)
    return _VISION_CLIENT


# ── Prompt construction ─────────────────────────────────────────────────────


_SYSTEM_PROMPT = """\
You are an analyst reading a chart on one page of an Indian biopharma annual report.

Rules (non-negotiable):
1. Reply ONLY with a JSON object — no markdown, no commentary.
2. Read the value directly from the chart for the requested KPI.
3. The "exact_quote" field MUST be a contiguous substring of the page caption / surrounding text. \
If the value is not annotated in the caption text, return "exact_quote": "".
4. If the chart does not contain the requested KPI, return {"value": null, "exact_quote": ""}.
5. Numbers go in plain form, e.g. 7.5 or 1234.56.

Schema:
{
  "value":       <number | null>,
  "unit":        "INR_cr" | "INR_mn" | "percent" | "count" | "ratio" | "raw",
  "currency":    "INR" | "USD" | null,
  "period":      "<canonical period | null>",
  "exact_quote": "<verbatim substring of the page caption / surrounding text, or empty>",
  "rationale":   "<one short sentence>"
}
"""


def _build_user_prompt(*, template: KpiTemplate, page_text: str, page_num: int) -> str:
    aliases = ", ".join(template.aliases[:8]) if template.aliases else "—"
    cap = page_text or "(no surrounding text on this page)"
    # Keep prompts short — moondream's context is small.
    if len(cap) > 1500:
        cap = cap[:1500] + " …"
    return (
        f"Page: {page_num}\n"
        f"KPI to extract: {template.kpi_key}\n"
        f"Label:          {template.label}\n"
        f"Unit:           {template.unit}\n"
        f"Aliases:        {aliases}\n"
        f"\n"
        f"Page caption / surrounding text:\n"
        f"{cap}\n"
        f"\n"
        f"Look at the chart on the attached image and reply with the JSON object."
    )


# ── Cache helpers ───────────────────────────────────────────────────────────


def _cache_key(model: str, system_prompt: str, user_prompt: str,
               image_bytes: bytes) -> str:
    h = hashlib.sha256()
    h.update(model.encode("utf-8"))
    h.update(b"\x00")
    h.update(system_prompt.encode("utf-8"))
    h.update(b"\x00")
    h.update(user_prompt.encode("utf-8"))
    h.update(b"\x00")
    h.update(image_bytes)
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


def _cache_store(cache_dir: Path, key: str, response: str, *, model: str) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f"{key}.json"
    try:
        with p.open("w", encoding="utf-8") as fh:
            json.dump({"model": model, "response": response}, fh)
    except OSError:
        pass  # best effort


# ── Public API ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ChartExtractorConfig:
    """Knobs the runner passes to the chart extractor."""

    model: str = "moondream"
    host: str = "http://127.0.0.1:11434"
    timeout: int = 180  # vision models are slow on CPU; mirror the engine default
    cache_dir: str = "kpi_engine/output/chart_cache"
    # Confidence stratification. Both stay below the 0.95 promotion gate
    # so chart rows always require human review.
    confidence_with_quote: float = 0.65
    confidence_no_caption: float = 0.50


def extract_kpi_via_chart(
    *,
    template: KpiTemplate,
    image_path: str | os.PathLike[str],
    page_text: str,
    page_num: int,
    doc_id: str,
    sector: str | None,
    is_consolidated: bool | None = None,
    cfg: ChartExtractorConfig | None = None,
    candidate: dict[str, Any] | None = None,
) -> KPIRow | None:
    """Run the vision fallback for one (kpi, chart-page) pair.

    Returns:
        * :class:`KPIRow` with verified quote and ``confidence_with_quote``
          when the chart yields a value AND the model's quote substring-
          matches ``page_text``.
        * :class:`KPIRow` with ``warnings=["no_quote"]`` and
          ``confidence_no_caption`` when ``page_text`` is empty AND the
          chart yields a value (caption-less chart, kept for review).
        * ``None`` when the model said "not on this chart", the JSON
          failed to parse, or a non-empty caption rejected the quote.
    """
    cfg = cfg or ChartExtractorConfig()
    img_path = Path(image_path)
    if not img_path.is_file():
        return None

    try:
        image_bytes = img_path.read_bytes()
    except OSError:
        return None

    user_prompt = _build_user_prompt(
        template=template, page_text=page_text, page_num=page_num,
    )
    cache_dir = Path(cfg.cache_dir)
    key = _cache_key(cfg.model, _SYSTEM_PROMPT, user_prompt, image_bytes)
    cached = _cache_lookup(cache_dir, key)

    if cached is not None:
        response = cached
    else:
        client = _get_client(cfg.host, cfg.model, cfg.timeout)
        # Vision client takes a file path, not bytes.
        response = client.call_vision(str(img_path), _SYSTEM_PROMPT, user_prompt)
        if response:
            _cache_store(cache_dir, key, response, model=cfg.model)

    if not response or not response.strip():
        return None

    try:
        payload = json.loads(response)
    except json.JSONDecodeError:
        # Models occasionally wrap JSON in ```json``` fences even with
        # strict prompts. Strip the opening fence line and the trailing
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
        return None
    quote = str(payload.get("exact_quote") or "")

    # ── Quote verification ───────────────────────────────────────────────
    has_caption = bool(page_text and page_text.strip())
    warnings_list: list[str] = []
    if has_caption:
        if not quote:
            # Caption exists but the model declined to cite it. Keep the
            # row for review rather than dropping silently.
            warnings_list.append("no_quote")
            confidence = cfg.confidence_no_caption
        elif not verify_quote(quote, page_text):
            # Hallucinated quote against a real caption — hard reject.
            return None
        else:
            confidence = cfg.confidence_with_quote
    else:
        # No surrounding text at all → can't verify; keep the row pending.
        warnings_list.append("no_quote")
        confidence = cfg.confidence_no_caption

    # ── Numeric coercion ─────────────────────────────────────────────────
    if isinstance(raw_value, (int, float)):
        value: float | None = float(raw_value)
        unit_str = str(payload.get("unit") or "raw")
        currency = payload.get("currency")
    else:
        value, unit_str, currency = parse_value(str(raw_value))

    period_str = payload.get("period")
    period = parse_period(str(period_str)) if period_str else None
    year = period["canonical"] if period else (
        str(period_str) if period_str else None
    )
    quarter = period["quarter"] if period else None

    # Cap stored quote at the verified substring (or empty if no caption).
    stored_quote = quote if has_caption and quote else ""

    return KPIRow(
        doc_id=doc_id,
        page=int(page_num),
        kpi_name=template.label,
        kpi_canonical=template.kpi_key,
        category="sector_kpi_chart",
        value_raw=str(raw_value),
        value=value,
        unit=unit_str,
        currency=currency,
        source_type="chart",
        confidence=confidence,
        year=year,
        section=None,
        context=stored_quote,
        table_id=None,
        period_quarter=quarter,
        is_consolidated=is_consolidated,
        exact_quote=stored_quote,
        path="vision",
        review_status="pending",
        warnings=list(warnings_list),
    )
