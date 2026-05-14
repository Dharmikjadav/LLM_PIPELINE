"""CLI for the promotion gate.

Usage
─────
    # Offline default — three JSON files written, no Mongo touch.
    python -m kpi_engine.run_promote \\
        --verified  kpi_engine/output/json/sector_kpis.json \\
        --rejected  kpi_engine/output/json/sector_kpis_rejected.json \\
        --output    kpi_engine/output \\
        --verbose

    # With Mongo upsert into the three collections.
    python -m kpi_engine.run_promote --mongo --verbose
"""

from __future__ import annotations

import argparse
import sys

from kpi_engine import config
from kpi_engine.promote import promote_and_save


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kpi_engine.run_promote",
        description="Split verified KPI rows into published / pending / rejected.",
    )
    ap.add_argument(
        "--verified",
        default=f"{config.DEFAULT_OUTPUT_DIR}/json/sector_kpis.json",
        help="Quote-verified rows from Pass B (Step 7).",
    )
    ap.add_argument(
        "--rejected",
        default=f"{config.DEFAULT_OUTPUT_DIR}/json/sector_kpis_rejected.json",
        help="Quote-rejected rows from Pass B (passed through to "
             "extractions_rejected.json).",
    )
    ap.add_argument(
        "--output",
        default=config.DEFAULT_OUTPUT_DIR,
        help="KPI engine output directory.",
    )
    ap.add_argument("--mongo", action="store_true",
                    help="Also upsert into MongoDB collections.")
    ap.add_argument("--mongo-uri", default=None,
                    help="Override MONGO_URI for this run.")
    ap.add_argument("--mongo-db", default=None,
                    help="Override MONGO_DB for this run.")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args(argv)

    try:
        summary = promote_and_save(
            verified_path=args.verified,
            rejected_path=args.rejected,
            output_dir=args.output,
            mongo=args.mongo,
            mongo_uri=args.mongo_uri,
            mongo_db=args.mongo_db,
            verbose=args.verbose,
        )
    except FileNotFoundError as exc:
        print(f"[promote] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"[promote] failed: {exc}", file=sys.stderr)
        return 1

    print(f"published: {summary['published']}  "
          f"pending: {summary['pending']}  "
          f"rejected: {summary['rejected']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
