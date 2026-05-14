"""CLI for running validators against an existing ``sector_kpis.json``.

Use this when you've edited the validator bands or added new
invariants and want to re-stamp warnings on rows that are already
quote-verified — without re-running rules / LLM / discovery.

Usage
─────
    python -m kpi_engine.run_validators \\
        --input  kpi_engine/output/json/sector_kpis.json \\
        --output kpi_engine/output/json/sector_kpis.json \\
        --verbose

The default ``--output`` is the same as ``--input`` so the file is
updated in place.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from kpi_engine import config
from kpi_engine.models.kpi import KPIRow
from kpi_engine.validators import validate_rows


def _row_from_dict(d: dict) -> KPIRow:
    """Reconstruct a :class:`KPIRow` from a JSON dict."""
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kpi_engine.run_validators",
        description="Re-run validators on an existing sector_kpis.json.",
    )
    ap.add_argument(
        "--input",
        default=f"{config.DEFAULT_OUTPUT_DIR}/json/sector_kpis.json",
        help="Path to the verified KPI rows JSON.",
    )
    ap.add_argument(
        "--output",
        default=None,
        help="Where to write the validated rows. Defaults to --input "
             "(in-place rewrite).",
    )
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args(argv)

    in_path = Path(args.input)
    out_path = Path(args.output) if args.output else in_path
    if not in_path.is_file():
        print(f"[validators] not found: {in_path}", file=sys.stderr)
        return 1

    with in_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, list):
        print(f"[validators] expected a JSON list, got {type(raw).__name__}",
              file=sys.stderr)
        return 1

    rows = [_row_from_dict(r) for r in raw]
    # Reset existing warnings before re-running so this is idempotent.
    for r in rows:
        r.warnings = []
    validate_rows(rows)

    counts = Counter(w for r in rows for w in r.warnings)
    with_warnings = sum(1 for r in rows if r.warnings)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump([asdict(r) for r in rows], fh, ensure_ascii=False, indent=2)

    print(f"[validators] {len(rows)} row(s); {with_warnings} carry warning(s).")
    if args.verbose and counts:
        print("[validators] warning counts:")
        for code, n in counts.most_common():
            print(f"  {code:<32s} {n:>4d}")
    print(f"[validators] wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
