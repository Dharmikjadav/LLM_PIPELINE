"""Pass B unified driver — runs rules, falls back to the LLM, verifies
quotes, persists the result.

Flow per discovered candidate
─────────────────────────────
1. Look up the deterministic rule for the candidate's ``kpi_key``.
2. If a rule is registered, run it. Rule rows ALL have ``path="rule"``
   and ``confidence=0.95``; we filter them by quote verification.
3. If no rule matched (no registration, OR registered but produced
   zero rows for THIS candidate's page), invoke the LLM fallback for
   this single ``(kpi_key, page)`` candidate. LLM rows have
   ``path="llm"`` and ``confidence=0.75``.
4. All rows — rule or LLM — are run through
   :func:`kpi_engine.quote_verifier.verify_rows`. Failures land in the
   rejected log with ``review_status="rejected"``.

Inputs
──────
* ``<unified_dir>/page_NNN.json``                — Step 6 unified pages.
* ``<output_dir>/json/discovered_kpis.json``     — Step 5 candidates.
* ``<pages_dir>/company.json`` (optional)        — Step 3 sector hint.

Outputs
───────
* ``<output_dir>/json/sector_kpis.json``         — verified rows.
* ``<output_dir>/json/sector_kpis_rejected.json`` — rejected rows.
* ``<output_dir>/summary_pass_b.json``           — counts per kpi /
                                                   per path / per
                                                   review_status.

Rule rows always run BEFORE LLM rows are considered. The LLM is
strictly a fallback path; it never overrides a rule's verdict for the
same ``(kpi_key, page)``.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from kpi_engine.discovery import _resolve_sector
from kpi_engine.llm_extractor import LlmExtractorConfig, extract_kpi_via_llm
from kpi_engine.models.kpi import KPIRow
from kpi_engine.period_parser import parse_period
from kpi_engine.quote_verifier import verify_rows
from kpi_engine.rules import get_rule
from kpi_engine.rules._helpers import RuleContext
from kpi_engine.validators import validate_rows
from lib.kpi_templates import JsonKpiTemplateStore, KpiTemplate


# ── Helpers ──────────────────────────────────────────────────────────────────


def _load_unified_pages(unified_dir: Path) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    for f in sorted(unified_dir.glob("page_*.json")):
        try:
            with f.open("r", encoding="utf-8") as fh:
                pages.append(json.load(fh))
        except Exception:  # noqa: BLE001
            continue
    return pages


def _index_pages_by_number(unified_pages: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for p in unified_pages:
        n = int(p.get("page") or 0)
        if n:
            out[n] = p
    return out


def _group_candidates(candidates: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """``{kpi_key: [candidate, ...]}``."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        k = str(c.get("kpi_key") or "")
        if k:
            groups[k].append(c)
    return groups


def _templates_for(sector: str | None,
                   templates_dir: str | os.PathLike[str] | None = None,
                   ) -> dict[str, KpiTemplate]:
    """``{kpi_key: KpiTemplate}`` — universal + sector merged. When sector
    is ``None`` we load every active sector so unmatched candidates can
    still be looked up by key."""
    store = JsonKpiTemplateStore(templates_dir)
    if sector is None or sector == "non_pharma":
        out: dict[str, KpiTemplate] = {}
        for s in (
            "universal",
            "formulations", "api_bulk_drug", "biotechnology",
            "hospitals_healthcare", "nutraceuticals", "medical_devices",
            "ophthalmic", "animal_health", "ayurveda",
        ):
            for k in store._load_one(s):
                out.setdefault(k.kpi_key, k)
        return out
    return {k.kpi_key: k for k in store.for_sector(sector)}


def _has_row_for_page(rows: list[KPIRow], page_num: int, kpi_key: str) -> bool:
    return any(r.page == page_num and r.kpi_canonical == kpi_key for r in rows)


# ── Public API ───────────────────────────────────────────────────────────────


def run_pass_b(
    *,
    unified_dir: str | os.PathLike[str],
    discovered_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    pages_dir: str | os.PathLike[str] | None = None,
    doc_id: str = "doc",
    sector: str | None = None,
    templates_dir: str | os.PathLike[str] | None = None,
    is_consolidated: bool | None = None,
    default_period: str | None = None,
    enable_llm_fallback: bool = True,
    llm_cfg: LlmExtractorConfig | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run the unified Pass B (rule + LLM + verifier) end-to-end.

    Returns a dict ``{"verified": [...], "rejected": [...],
    "summary": {...}}`` so callers can persist or stream.
    """
    unified_path = Path(unified_dir)
    if not unified_path.is_dir():
        raise FileNotFoundError(f"unified_dir does not exist: {unified_dir}")
    discovered_path = Path(discovered_path)
    if not discovered_path.is_file():
        raise FileNotFoundError(f"discovered file missing: {discovered_path}")

    with discovered_path.open("r", encoding="utf-8") as fh:
        disc = json.load(fh)
    candidates = list(disc.get("candidates") or [])
    discovered_sector = disc.get("sector")

    # Sector resolution: explicit override → discovered_kpis.json → company.json
    pages_path = Path(pages_dir) if pages_dir else unified_path.parent
    if sector is None:
        sector = discovered_sector or _resolve_sector(
            pages_path, sector_override=None,
        )

    unified_pages = _load_unified_pages(unified_path)
    page_index = _index_pages_by_number(unified_pages)
    page_texts = {pn: str(p.get("text") or "") for pn, p in page_index.items()}

    templates = _templates_for(sector, templates_dir)
    candidates_by_kpi = _group_candidates(candidates)

    default_p = parse_period(default_period) if default_period else None

    if verbose:
        print(f"[pass_b] sector={sector!r}  candidates={len(candidates)}  "
              f"templates={len(templates)}  unified_pages={len(unified_pages)}  "
              f"llm_fallback={'on' if enable_llm_fallback else 'off'}")

    all_rows: list[KPIRow] = []

    # ── Rule path ──────────────────────────────────────────────────────────
    rule_pass_count = defaultdict(int)
    for kpi_key, kpi_cands in candidates_by_kpi.items():
        rule = get_rule(kpi_key)
        if rule is None:
            continue
        ctx = RuleContext(
            doc_id=doc_id,
            sector=sector,
            unified_pages=unified_pages,
            candidates=kpi_cands,
            default_period=default_p,
            is_consolidated=is_consolidated,
        )
        try:
            rule_rows = rule(ctx)
        except Exception as exc:  # noqa: BLE001 — never crash the runner
            if verbose:
                print(f"  [rule:{kpi_key}] error: {exc}")
            continue
        rule_pass_count[kpi_key] += len(rule_rows)
        all_rows.extend(rule_rows)
        if verbose and rule_rows:
            print(f"  [rule:{kpi_key}] {len(rule_rows)} row(s)")

    # ── LLM fallback path ─────────────────────────────────────────────────
    llm_attempts = 0
    llm_added = 0
    if enable_llm_fallback:
        for cand in candidates:
            kpi_key = str(cand.get("kpi_key") or "")
            page_num = int(cand.get("page") or 0)
            if not kpi_key or not page_num:
                continue
            template = templates.get(kpi_key)
            if template is None:
                continue
            # Skip if rule has already produced a row for THIS (kpi, page).
            if _has_row_for_page(all_rows, page_num, kpi_key):
                continue
            # Also skip if THIS kpi has a registered rule that ran but
            # returned nothing AND the rule is the deterministic owner —
            # we still let LLM try, but tag the row at lower confidence
            # (the configured 0.75) so promotion stays gated.
            page_text = page_texts.get(page_num, "")
            if not page_text:
                continue
            llm_attempts += 1
            try:
                row = extract_kpi_via_llm(
                    template=template,
                    candidate=cand,
                    page_text=page_text,
                    doc_id=doc_id,
                    sector=sector,
                    is_consolidated=is_consolidated,
                    cfg=llm_cfg,
                )
            except Exception as exc:  # noqa: BLE001
                if verbose:
                    print(f"  [llm:{kpi_key}@p{page_num}] error: {exc}")
                continue
            if row is None:
                continue
            llm_added += 1
            all_rows.append(row)
            if verbose:
                print(f"  [llm:{kpi_key}@p{page_num}] value={row.value}")

    # ── Quote verification ───────────────────────────────────────────────
    verified, rejected = verify_rows(all_rows, page_texts=page_texts)

    # ── Plausibility validators (Step 8) ─────────────────────────────────
    # Rejected rows already have review_status="rejected"; running
    # validators on them only adds noise. Verified rows stay
    # review_status="pending" — the validators only mutate ``warnings``,
    # which Step 9's promotion gate then reads.
    validate_rows(verified)
    rows_with_warnings = sum(1 for r in verified if r.warnings)

    # ── Summary ──────────────────────────────────────────────────────────
    by_kpi: dict[str, int] = defaultdict(int)
    by_path: dict[str, int] = defaultdict(int)
    by_status: dict[str, int] = defaultdict(int)
    for r in all_rows:
        by_kpi[r.kpi_canonical] += 1
        by_path[r.path or "legacy"] += 1
        by_status[r.review_status] += 1

    summary = {
        "sector":             sector,
        "doc_id":             doc_id,
        "candidates":         len(candidates),
        "rule_attempts":      sum(rule_pass_count.values()),
        "rule_emitted":       sum(1 for r in all_rows if r.path == "rule"),
        "llm_attempts":       llm_attempts,
        "llm_emitted":        llm_added,
        "verified":           len(verified),
        "rejected":           len(rejected),
        "with_warnings":      rows_with_warnings,
        "by_kpi":             dict(sorted(by_kpi.items())),
        "by_path":            dict(sorted(by_path.items())),
        "by_review_status":   dict(sorted(by_status.items())),
    }
    if verbose:
        print(f"[pass_b] verified={len(verified)}  rejected={len(rejected)}  "
              f"with_warnings={rows_with_warnings}  "
              f"rule_emitted={summary['rule_emitted']}  "
              f"llm_emitted={summary['llm_emitted']}")

    return {"verified": verified, "rejected": rejected, "summary": summary}


def run_pass_b_and_save(
    *,
    unified_dir: str | os.PathLike[str],
    discovered_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    pages_dir: str | os.PathLike[str] | None = None,
    doc_id: str = "doc",
    sector: str | None = None,
    templates_dir: str | os.PathLike[str] | None = None,
    is_consolidated: bool | None = None,
    default_period: str | None = None,
    enable_llm_fallback: bool = True,
    llm_cfg: LlmExtractorConfig | None = None,
    verbose: bool = False,
) -> tuple[Path, Path, Path]:
    """Run :func:`run_pass_b` and persist the three result files.

    Returns ``(verified_path, rejected_path, summary_path)``.
    """
    result = run_pass_b(
        unified_dir=unified_dir,
        discovered_path=discovered_path,
        output_dir=output_dir,
        pages_dir=pages_dir,
        doc_id=doc_id,
        sector=sector,
        templates_dir=templates_dir,
        is_consolidated=is_consolidated,
        default_period=default_period,
        enable_llm_fallback=enable_llm_fallback,
        llm_cfg=llm_cfg,
        verbose=verbose,
    )

    out_root = Path(output_dir)
    json_dir = out_root / "json"
    json_dir.mkdir(parents=True, exist_ok=True)

    ver_path = json_dir / "sector_kpis.json"
    rej_path = json_dir / "sector_kpis_rejected.json"
    sum_path = out_root / "summary_pass_b.json"

    with ver_path.open("w", encoding="utf-8") as fh:
        json.dump([asdict(r) for r in result["verified"]],
                  fh, ensure_ascii=False, indent=2)
    with rej_path.open("w", encoding="utf-8") as fh:
        json.dump([asdict(r) for r in result["rejected"]],
                  fh, ensure_ascii=False, indent=2)
    with sum_path.open("w", encoding="utf-8") as fh:
        json.dump(result["summary"], fh, ensure_ascii=False, indent=2)

    if verbose:
        print(f"[pass_b] wrote {ver_path}")
        print(f"[pass_b] wrote {rej_path}")
        print(f"[pass_b] wrote {sum_path}")
    return ver_path, rej_path, sum_path
