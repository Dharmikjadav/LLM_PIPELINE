"""Interactive human-review CLI for ``kpis_pending.json``.

Use after the promotion gate to walk through rows that need human
adjudication: LLM-path rows, low-confidence rows, rule-path rows that
tripped a validator. Each row is shown one at a time with its quote,
period, value, confidence, source, and any warnings; the reviewer
chooses ``[a]ccept``, ``[r]eject``, ``[s]kip``, ``[v]iew page``, or
``[q]uit``.

Decisions persist immediately — accepted rows move to
``kpis_published.json``, rejected rows move to
``extractions_rejected.json``, and the pending file is rewritten so
re-running the CLI resumes where you left off.

Optional Mongo mirror
─────────────────────
Pass ``--mongo`` to also reflect each decision through
:class:`lib.kpi_storage.MongoKpiStore`. The JSON files remain the
source of truth; Mongo is a query-side mirror.

Usage
─────
    python -m kpi_engine.review \\
        --pending   kpi_engine/output/json/kpis_pending.json \\
        --published kpi_engine/output/json/kpis_published.json \\
        --rejected  kpi_engine/output/json/extractions_rejected.json \\
        --pages-dir output

    # Filter to one KPI:
    python -m kpi_engine.review --kpi rnd_pct_revenue
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from kpi_engine import config
from kpi_engine.models.kpi import KPIRow
from kpi_engine.promote import _read_rows_from_file, _write_rows


def _print_row(row: KPIRow, idx: int, total: int) -> None:
    print()
    print(f"[{idx + 1}/{total}] {row.kpi_canonical}  ({row.kpi_name})")
    print(f"  doc_id:        {row.doc_id}")
    print(f"  page:          {row.page}")
    print(f"  value:         {row.value}  (raw: {row.value_raw!r}, unit: {row.unit})")
    if row.year:
        print(f"  period:        {row.year}"
              + (f"  Q{row.period_quarter}" if row.period_quarter else ""))
    if row.is_consolidated is not None:
        print(f"  consolidated:  {row.is_consolidated}")
    print(f"  confidence:    {row.confidence:.2f}  (path={row.path or '?'}, "
          f"source={row.source_type})")
    if row.section:
        print(f"  section:       {row.section}")
    if row.table_id:
        print(f"  table_id:      {row.table_id}")
    if row.warnings:
        print(f"  warnings:      {', '.join(row.warnings)}")
    quote = (row.exact_quote or row.context or "").strip()
    if quote:
        # Wrap long quotes for readability.
        print(f"  quote:")
        chunk_size = 90
        for i in range(0, len(quote), chunk_size):
            print(f"    {quote[i:i + chunk_size]}")


def _load_page_text(pages_dir: Path | None, page_num: int) -> str | None:
    if pages_dir is None:
        return None
    for sub in ("unified", "json"):
        p = pages_dir / sub / f"page_{page_num:03d}.json"
        if not p.is_file():
            continue
        try:
            with p.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(data, dict):
            for k in ("text", "raw_text"):
                if data.get(k):
                    return str(data[k])
    return None


def _ask(prompt: str) -> str:
    """Read one keystroke / line from stdin. Returns lowercased first char."""
    try:
        s = input(prompt)
    except EOFError:
        return "q"
    s = s.strip().lower()
    return s[:1] if s else ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kpi_engine.review",
        description="Walk pending KPI rows; accept / reject one at a time.",
    )
    ap.add_argument(
        "--pending",
        default=f"{config.DEFAULT_OUTPUT_DIR}/json/kpis_pending.json",
    )
    ap.add_argument(
        "--published",
        default=f"{config.DEFAULT_OUTPUT_DIR}/json/kpis_published.json",
    )
    ap.add_argument(
        "--rejected",
        default=f"{config.DEFAULT_OUTPUT_DIR}/json/extractions_rejected.json",
    )
    ap.add_argument(
        "--pages-dir",
        default=config.DEFAULT_PAGES_DIR,
        help="pdf_parser output dir; used for [v]iew page text "
             "(looks at unified/ then json/).",
    )
    ap.add_argument("--kpi", default=None,
                    help="Only review rows whose kpi_canonical matches.")
    ap.add_argument("--mongo", action="store_true",
                    help="Mirror each decision into MongoDB.")
    ap.add_argument("--mongo-uri", default=None)
    ap.add_argument("--mongo-db", default=None)
    args = ap.parse_args(argv)

    pending_path = Path(args.pending)
    published_path = Path(args.published)
    rejected_path = Path(args.rejected)
    pages_dir = Path(args.pages_dir) if args.pages_dir else None

    pending = _read_rows_from_file(pending_path)
    published = _read_rows_from_file(published_path)
    rejected = _read_rows_from_file(rejected_path)

    if args.kpi:
        review_set = [r for r in pending if r.kpi_canonical == args.kpi]
        skipped = [r for r in pending if r.kpi_canonical != args.kpi]
    else:
        review_set = list(pending)
        skipped = []

    if not review_set:
        print(f"[review] nothing to review in {pending_path}")
        return 0

    print(f"[review] {len(review_set)} pending row(s)" +
          (f" (filtered to {args.kpi})" if args.kpi else ""))
    print("[review] commands: [a]ccept  [r]eject  [s]kip  [v]iew page  [q]uit")

    mongo_store = None
    if args.mongo:
        from lib.kpi_storage import MongoKpiStore  # noqa: PLC0415
        mongo_store = MongoKpiStore(uri=args.mongo_uri, db_name=args.mongo_db)

    new_pending: list[KPIRow] = list(skipped)
    n_accepted = n_rejected = n_skipped = 0
    quit_requested = False

    for idx, row in enumerate(review_set):
        _print_row(row, idx, len(review_set))
        while True:
            choice = _ask("> ")
            if choice == "a":
                row.review_status = "published"
                published.append(row)
                if mongo_store is not None:
                    try:
                        mongo_store.promote_one(row)
                    except Exception as exc:  # noqa: BLE001
                        print(f"  [warn] mongo promote_one failed: {exc}")
                n_accepted += 1
                break
            if choice == "r":
                row.review_status = "rejected"
                rejected.append(row)
                if mongo_store is not None:
                    try:
                        mongo_store.reject_one(row)
                    except Exception as exc:  # noqa: BLE001
                        print(f"  [warn] mongo reject_one failed: {exc}")
                n_rejected += 1
                break
            if choice == "s":
                new_pending.append(row)
                n_skipped += 1
                break
            if choice == "v":
                txt = _load_page_text(pages_dir, row.page)
                if txt is None:
                    print(f"  [no page text found for page {row.page}]")
                else:
                    print(f"  ── page {row.page} text ──")
                    for line in txt.splitlines():
                        print(f"  {line}")
                    print(f"  ── end page {row.page} ──")
                continue
            if choice == "q":
                # Anything we haven't decided yet stays pending.
                new_pending.extend(review_set[idx:])
                quit_requested = True
                break
            print("  [a]ccept | [r]eject | [s]kip | [v]iew page | [q]uit")
        if quit_requested:
            break

    # Persist all three files.
    _write_rows(pending_path, new_pending)
    _write_rows(published_path, published)
    _write_rows(rejected_path, rejected)

    print()
    print(f"[review] accepted={n_accepted}  rejected={n_rejected}  "
          f"skipped={n_skipped}  remaining_pending={len(new_pending)}")
    print(f"[review] wrote {pending_path}")
    print(f"[review] wrote {published_path}")
    print(f"[review] wrote {rejected_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
