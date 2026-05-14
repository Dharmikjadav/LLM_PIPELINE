"""Bulk-load every JSON in :file:`config/kpi_templates/` into the
MongoDB ``kpi_templates`` collection.

Idempotent: each entry is upserted on ``(sector, kpi_key)``. Re-running
with edited templates updates in place.

Usage
─────
    python scripts/seed_kpi_templates.py
    python scripts/seed_kpi_templates.py --templates-dir config/kpi_templates
    python scripts/seed_kpi_templates.py --dry-run

The offline pipeline does NOT need this script — it reads
``JsonKpiTemplateStore`` directly. Run this only when you want the
templates queryable from a separate process.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.kpi_templates import JsonKpiTemplateStore, MongoKpiTemplateStore  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="seed_kpi_templates",
        description="Upsert config/kpi_templates/*.json into MongoDB.",
    )
    ap.add_argument(
        "--templates-dir",
        default=str(ROOT / "config" / "kpi_templates"),
        help="Path to the templates directory (default: config/kpi_templates).",
    )
    ap.add_argument("--mongo-uri", default=None,
                    help="Override MONGO_URI for this run.")
    ap.add_argument("--mongo-db", default=None,
                    help="Override MONGO_DB for this run.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print counts per sector without touching Mongo.")
    args = ap.parse_args(argv)

    store = JsonKpiTemplateStore(args.templates_dir)
    all_kpis = store.all()
    by_sector: dict[str, int] = {}
    for k in all_kpis:
        by_sector[k.sector] = by_sector.get(k.sector, 0) + 1

    if args.dry_run:
        for sector in sorted(by_sector):
            print(f"  {sector:<22s}  {by_sector[sector]:>3d} KPIs")
        print(f"[dry-run] {len(all_kpis)} total KPIs from {args.templates_dir}")
        return 0

    mongo = MongoKpiTemplateStore(uri=args.mongo_uri, db_name=args.mongo_db)
    n = mongo.upsert_many(all_kpis)
    print(f"[seed_kpi_templates] upserted {n} KPI templates into "
          f"{mongo._db_name}.{mongo._collection_name}")
    for sector in sorted(by_sector):
        print(f"  {sector:<22s}  {by_sector[sector]:>3d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
