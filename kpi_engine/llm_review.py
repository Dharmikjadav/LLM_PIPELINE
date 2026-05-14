"""
Optional LLM verification pass for low-confidence prose-extracted KPIs.

Why
───
The prose extractor in ``kpi_engine.extractors.text_extractor`` scores
hits on regex matches around catalog patterns. When a year is detected
in the surrounding ±200 chars the row gets ``PROSE_WITH_YEAR_CONFIDENCE``
(0.75); otherwise it gets ``PROSE_NO_YEAR_CONFIDENCE`` (0.55) — both
above the 0.40 floor and shipped to ``all_kpis.json`` regardless of
whether the regex actually grabbed the right number.

Two failure modes are common:

  • The regex captured a stray figure that happens to sit next to a KPI
    keyword ("EPS data was published" → '23' from a page number).
  • Indian numbering caused a unit error ("23 lakh" parsed as 23 when
    the surrounding sentence makes it clear the value is "23 crore").

This module sends each low-confidence prose row to a local Ollama model
and asks: *given the surrounding context, is this value correct, and if
not, what is the right value?* The LLM either confirms (we raise the
confidence to ``LLM_CONFIRMED_CONFIDENCE``), corrects (replaces value
and value_raw, raises confidence), or rejects (we drop the row).

Opt-in
──────
Triggered only when ``run_extractor.py --kpi-llm-review`` (or the
``run_pipeline.py`` equivalent) is passed. Fully offline (Ollama-only).

Cost
────
One LLM call per low-confidence prose row. On a 290-page report the
prose extractor typically returns 30-80 rows; only ~half are below the
review threshold, so the worst case is ~40 calls. With qwen2.5:3b on
CPU at ~4-8 s/call that's 3-5 min added — bearable for nightly runs.
The caller can lower ``--kpi-review-threshold`` to skip more rows.
"""

from __future__ import annotations

import warnings
from typing import Any

from lib.json_repair import extract_json
from lib.ollama_client import OllamaClient
from kpi_engine.models.kpi import KPIRow
from kpi_engine.normalizer import parse_value

# Default confidence floor for review eligibility. Rows ABOVE this stay
# untouched (table extractions all sit at 0.85, so they never enter the
# reviewer). Tunable via the CLI arg.
DEFAULT_REVIEW_THRESHOLD = 0.70

# When the LLM confirms a row, raise its confidence to this value so
# downstream KPI lookup treats it on par with table-sourced data.
LLM_CONFIRMED_CONFIDENCE = 0.85

# When the LLM corrects a value, the row is just-as-grounded but the
# original capture was wrong — we raise it slightly less than confirmed
# so the audit trail (corrected vs confirmed) survives in confidence.
LLM_CORRECTED_CONFIDENCE = 0.80

# Per-call generation cap. The reviewer should emit a JSON object with
# at most three short fields; 200 tokens is plenty.
NUM_PREDICT = 200

_SYSTEM_PROMPT = (
    "You are a precise financial-data verifier. You will be given a KPI "
    "If the answer exists as a continuous paragraph, return it fully instead of summarizing."
    "value our heuristic regex extracted from a PDF, and the ±200 chars "
    "of surrounding text. You decide if the captured value is the right "
    "answer for that KPI in that period.\n\n"
    "Reply with ONLY a JSON object in this exact schema:\n"
    '  {"verdict": "confirm"|"correct"|"reject", '
    '"corrected_value": <number or null>, '
    '"corrected_unit": "percent"|"inr"|"usd"|"ratio"|"number"|null, '
    '"reasoning": "<one short sentence>"}\n\n'
    "Rules:\n"
    "- 'confirm' = the captured value IS the correct value for this KPI.\n"
    "- 'correct' = there IS a value for this KPI in the context but it's "
    "different from what was captured. Provide corrected_value.\n"
    "- 'reject' = no value for this KPI is present in the context, OR the "
    "context is about a different metric, OR the captured number is a "
    "stray (page number, year, footnote ref).\n"
    "- corrected_value must be a plain number (no units, no commas).\n"
    "- corrected_unit only required for 'correct'; reuse the input unit "
    "when the change is purely numeric."
)

_USER_TEMPLATE = (
    "KPI: {canonical} ({category})\n"
    "Captured value: {value} (raw: {value_raw!r})\n"
    "Captured unit: {unit}\n"
    "Year: {year}\n"
    "Quarter: {quarter}\n\n"
    "Surrounding context:\n{context}\n\n"
    "Decide and reply with the JSON object only."
)


def _build_user(row: KPIRow) -> str:
    return _USER_TEMPLATE.format(
        canonical=row.kpi_canonical,
        category=row.category,
        value=row.value,
        value_raw=row.value_raw,
        unit=row.unit,
        year=row.year or "n/a",
        quarter=f"Q{row.period_quarter}" if row.period_quarter else "n/a",
        context=(row.context or "")[:1000],
    )


def _apply_verdict(row: KPIRow, parsed: dict[str, Any]) -> KPIRow | None:
    """Mutate ``row`` per LLM verdict; return the row, or None if rejected."""
    verdict = str(parsed.get("verdict", "")).strip().lower()
    if verdict == "confirm":
        row.confidence = max(row.confidence, LLM_CONFIRMED_CONFIDENCE)
        return row
    if verdict == "reject":
        return None
    if verdict == "correct":
        cv = parsed.get("corrected_value")
        if isinstance(cv, (int, float)):
            row.value = float(cv)
            row.value_raw = f"{cv} (LLM-corrected)"
            cu = parsed.get("corrected_unit")
            if isinstance(cu, str) and cu:
                row.unit = cu
            row.confidence = max(row.confidence, LLM_CORRECTED_CONFIDENCE)
            return row
        # 'correct' verdict without a usable value: treat as reject so
        # the user doesn't ship a row the LLM said was wrong.
        return None
    # Unknown verdict — leave the row untouched (safer than dropping).
    return row


def review_rows(
    rows: list[KPIRow],
    *,
    threshold: float = DEFAULT_REVIEW_THRESHOLD,
    model: str = "qwen2.5:3b",
    host: str = "http://localhost:11434",
    timeout: int = 60,
    verbose: bool = False,
) -> tuple[list[KPIRow], dict[str, int]]:
    """Review every prose row whose confidence is below ``threshold``.

    Table-sourced rows are never reviewed (they already sit at 0.85 and
    a regex-free LLM second-guess on a structured cell is a net cost).

    Returns ``(rows_after_review, stats)``. ``stats`` is suitable for
    inclusion in the extractor's summary JSON.
    """
    client = OllamaClient(host=host, text_model=model, timeout=timeout)

    # Pre-flight: if Ollama is down we skip the pass with a warning rather
    # than failing extraction. The caller already validated availability
    # at run_pipeline / run_extractor entry.
    if not client.health_check(refresh=True):
        warnings.warn(
            "[kpi_engine.llm_review] Ollama unreachable — skipping review pass."
        )
        return rows, {"reviewed": 0, "confirmed": 0, "corrected": 0,
                      "rejected": 0, "skipped": 0}

    if not client.is_model_available(model):
        warnings.warn(
            f"[kpi_engine.llm_review] model '{model}' not pulled — "
            f"skipping review pass."
        )
        return rows, {"reviewed": 0, "confirmed": 0, "corrected": 0,
                      "rejected": 0, "skipped": 0}

    eligible = [
        r for r in rows
        if r.source_type == "prose" and r.confidence < threshold
    ]
    if verbose:
        print(f"[kpi_engine.llm_review] reviewing {len(eligible)} of "
              f"{len(rows)} row(s) (threshold={threshold})")

    out: list[KPIRow] = []
    stats = {"reviewed": 0, "confirmed": 0, "corrected": 0,
             "rejected": 0, "skipped": 0}

    eligible_ids = {id(r) for r in eligible}
    for r in rows:
        if id(r) not in eligible_ids:
            out.append(r)
            continue

        stats["reviewed"] += 1
        before_conf = r.confidence

        try:
            raw = client.generate(
                system=_SYSTEM_PROMPT,
                user=_build_user(r),
                json_mode=True,
                temperature=0.0,
                timeout=timeout,
                extra_options={"num_predict": NUM_PREDICT},
            )
        except Exception as exc:
            warnings.warn(f"[kpi_engine.llm_review] LLM call failed: {exc}")
            out.append(r)
            stats["skipped"] += 1
            continue

        parsed = extract_json(raw)
        if not isinstance(parsed, dict):
            out.append(r)
            stats["skipped"] += 1
            continue

        result = _apply_verdict(r, parsed)
        verdict = str(parsed.get("verdict", "")).strip().lower()

        if result is None:
            stats["rejected"] += 1
            if verbose:
                reason = parsed.get("reasoning", "")[:80]
                print(f"  - rejected {r.kpi_canonical} p{r.page} "
                      f"({r.value_raw!r}): {reason}")
            continue

        out.append(result)
        if verdict == "confirm":
            stats["confirmed"] += 1
        elif verdict == "correct":
            stats["corrected"] += 1
            if verbose:
                print(f"  ~ corrected {r.kpi_canonical} p{r.page}: "
                      f"{r.value_raw} → {result.value} "
                      f"(conf {before_conf:.2f}→{result.confidence:.2f})")

    return out, stats
