"""Promotion gate — split verified Pass-B output into three buckets.

The auto-promotion contract (from Step 9 of the upgrade plan)
─────────────────────────────────────────────────────────────
A row auto-promotes from ``pending → published`` when **all three**
conditions hold:

    confidence ≥ 0.95   AND   path == "rule"   AND   warnings == []

If any of these fails, the row stays ``pending`` for human review.
Rows that already have ``review_status == "rejected"`` (quote-verifier
failures from Step 7) flow through to ``extractions_rejected.json``
unchanged.

Why three buckets and not two
─────────────────────────────
* **published** — rows the user can rely on without further review.
  Pure rule-path output that passed both quote verification and every
  validator. Step 10's QA layer will look up KPIs from here.
* **pending**   — verified-quote rows that need either tighter rules,
  validator tuning, or a human glance. LLM rows always land here.
* **rejected**  — quote-unverifiable rows. Kept for audit; never
  surfaced at QA time.

Outputs
───────
JSON files mirror the Mongo collection names so they're easy to swap
between offline and Mongo-backed deployments:

    <output_dir>/json/kpis_published.json
    <output_dir>/json/kpis_pending.json
    <output_dir>/json/extractions_rejected.json
    <output_dir>/summary_promotion.json

Optional Mongo upsert
─────────────────────
Pass ``mongo=True`` (and optionally a custom URI / DB) to additionally
upsert the three buckets into MongoDB through
:class:`lib.kpi_storage.MongoKpiStore`. Idempotent: re-running on the
same document updates rows in place via the composite ``_id``.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from kpi_engine.models.kpi import KPIRow

# Auto-promotion thresholds. Tweaking these is rare; keep them as
# module constants so the contract is greppable.
PROMOTION_MIN_CONFIDENCE: float = 0.95
PROMOTION_REQUIRED_PATH: str = "rule"


# ── Helpers ──────────────────────────────────────────────────────────────────


def _row_from_dict(d: dict) -> KPIRow:
    """Reconstruct a KPIRow from a JSON dict (mirrors run_validators)."""
    return KPIRow(
        doc_id=d.get("doc_id", ""),
        page=int(d.get("page") or 0),
        kpi_name=d.get("kpi_name", ""),
        kpi_canonical=d.get("kpi_canonical", ""),
        category=d.get("category", ""),
        value_raw=d.get("value_raw", ""),
        value=d.get("value"),
        unit=d.get("unit", ""),
        currency=d.get("currency"),
        source_type=d.get("source_type", ""),
        confidence=float(d.get("confidence") or 0),
        year=d.get("year"),
        section=d.get("section"),
        context=d.get("context"),
        table_id=d.get("table_id"),
        period_quarter=d.get("period_quarter"),
        is_consolidated=d.get("is_consolidated"),
        exact_quote=d.get("exact_quote", ""),
        path=d.get("path", ""),
        review_status=d.get("review_status", "pending"),
        warnings=list(d.get("warnings") or []),
    )


def _read_rows_from_file(path: Path) -> list[KPIRow]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:  # noqa: BLE001
        return []
    if not isinstance(data, list):
        return []
    return [_row_from_dict(r) for r in data if isinstance(r, dict)]


def _write_rows(path: Path, rows: list[KPIRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump([asdict(r) for r in rows], fh, ensure_ascii=False, indent=2)


# ── Promotion logic ──────────────────────────────────────────────────────────


def can_auto_promote(row: KPIRow) -> bool:
    """Return True iff ``row`` meets the auto-promotion contract.

    Rejected rows always fail this check — they were already
    terminated by the quote verifier.
    """
    if row.review_status == "rejected":
        return False
    if (row.confidence or 0) < PROMOTION_MIN_CONFIDENCE:
        return False
    if row.path != PROMOTION_REQUIRED_PATH:
        return False
    if row.warnings:
        return False
    return True


def promote_rows(
    verified_rows: Iterable[KPIRow],
    rejected_rows: Iterable[KPIRow] = (),
) -> tuple[list[KPIRow], list[KPIRow], list[KPIRow]]:
    """Split rows into ``(published, pending, rejected)``.

    Mutations:
        * Rows that meet the gate get ``review_status = "published"``.
        * Other verified rows keep ``review_status = "pending"`` (the
          quote verifier already set it).
        * Rejected rows pass through unchanged.

    Idempotent — running twice yields the same split.
    """
    published: list[KPIRow] = []
    pending: list[KPIRow] = []
    for row in verified_rows:
        if can_auto_promote(row):
            row.review_status = "published"
            published.append(row)
        else:
            # Make sure status is pending (defensive — verifier should
            # have set this, but this keeps the contract obvious).
            if row.review_status not in ("pending", "rejected"):
                row.review_status = "pending"
            if row.review_status == "rejected":
                continue   # passed in by mistake — handled below
            pending.append(row)
    rejected = list(rejected_rows)
    return published, pending, rejected


# ── Disk + (optional) Mongo orchestration ───────────────────────────────────


def promote_and_save(
    *,
    verified_path: str | os.PathLike[str],
    rejected_path: str | os.PathLike[str] | None,
    output_dir: str | os.PathLike[str],
    mongo: bool = False,
    mongo_uri: str | None = None,
    mongo_db: str | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Read verified + rejected JSON, run the gate, persist three files.

    When ``mongo=True``, also upserts each bucket into the Mongo
    collections via :class:`lib.kpi_storage.MongoKpiStore`.

    Returns a summary dict with counts.
    """
    verified_path = Path(verified_path)
    rejected_path = Path(rejected_path) if rejected_path else None
    output_dir = Path(output_dir)

    verified = _read_rows_from_file(verified_path)
    rejected_in = _read_rows_from_file(rejected_path) if rejected_path else []
    if verbose:
        print(f"[promote] verified rows in: {len(verified)}  "
              f"rejected rows in: {len(rejected_in)}")

    published, pending, rejected = promote_rows(verified, rejected_in)

    json_dir = output_dir / "json"
    json_dir.mkdir(parents=True, exist_ok=True)
    pub_path = json_dir / "kpis_published.json"
    pen_path = json_dir / "kpis_pending.json"
    rej_path = json_dir / "extractions_rejected.json"
    sum_path = output_dir / "summary_promotion.json"

    _write_rows(pub_path, published)
    _write_rows(pen_path, pending)
    _write_rows(rej_path, rejected)

    by_block_published: dict[str, int] = defaultdict(int)
    for r in pending:
        # Pinpoint why each pending row didn't auto-promote — useful
        # when a reviewer is deciding which validator to relax.
        if (r.confidence or 0) < PROMOTION_MIN_CONFIDENCE:
            by_block_published["low_confidence"] += 1
        if r.path != PROMOTION_REQUIRED_PATH:
            by_block_published["non_rule_path"] += 1
        if r.warnings:
            by_block_published["has_warnings"] += 1

    summary = {
        "verified_in":      len(verified),
        "rejected_in":      len(rejected_in),
        "published":        len(published),
        "pending":          len(pending),
        "rejected":         len(rejected),
        "pending_blocks":   dict(by_block_published),
        "promotion_rule":   {
            "min_confidence": PROMOTION_MIN_CONFIDENCE,
            "required_path":  PROMOTION_REQUIRED_PATH,
            "warnings":       "must be empty",
        },
    }

    with sum_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    if verbose:
        print(f"[promote] published={len(published)}  pending={len(pending)}  "
              f"rejected={len(rejected)}")
        if by_block_published:
            print(f"[promote] pending blocked by: {dict(by_block_published)}")
        print(f"[promote] wrote {pub_path}")
        print(f"[promote] wrote {pen_path}")
        print(f"[promote] wrote {rej_path}")
        print(f"[promote] wrote {sum_path}")

    # ── Optional Mongo upsert ───────────────────────────────────────────
    if mongo:
        from lib.kpi_storage import MongoKpiStore  # noqa: PLC0415
        store = MongoKpiStore(uri=mongo_uri, db_name=mongo_db)
        try:
            n_pub = store.upsert_published(published)
            n_pen = store.upsert_pending(pending)
            n_rej = store.upsert_rejected(rejected)
            if verbose:
                print(f"[promote] mongo: published={n_pub}  pending={n_pen}  "
                      f"rejected={n_rej}")
            summary["mongo"] = {
                "published": n_pub, "pending": n_pen, "rejected": n_rej,
                "uri": store._uri, "db": store._db_name,
            }
        except Exception as exc:  # noqa: BLE001
            print(f"[promote] mongo upsert failed: {exc}")
            summary["mongo_error"] = str(exc)

    return summary
