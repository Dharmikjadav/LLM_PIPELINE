"""Bulk-load :file:`config/companies_seed.json` into the MongoDB
``companies`` collection.

Idempotent: every entry is upserted on ``company_id``. Re-running with
an updated seed file edits in place.

Usage
─────
    python scripts/seed_companies.py
    python scripts/seed_companies.py --seed config/companies_seed.json
    python scripts/seed_companies.py --mongo-uri mongodb://localhost:27017

Environment overrides:
    MONGO_URI    — connection string (default: mongodb://localhost:27017)
    MONGO_DB     — database name      (default: pageindex)

Requires :mod:`pymongo`. The offline pipeline does NOT need this script
to run; it reads :class:`lib.companies.JsonCompanyStore` directly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make sure ``lib.companies`` resolves regardless of the cwd.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.companies import JsonCompanyStore, MongoCompanyStore  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="seed_companies",
        description="Upsert config/companies_seed.json into MongoDB.",
    )
    ap.add_argument(
        "--seed",
        default=str(ROOT / "config" / "companies_seed.json"),
        help="Path to the seed JSON (default: config/companies_seed.json).",
    )
    ap.add_argument("--mongo-uri", default=None,
                    help="Override MONGO_URI for this run.")
    ap.add_argument("--mongo-db", default=None,
                    help="Override MONGO_DB for this run.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print what would be upserted without touching Mongo.")
    args = ap.parse_args(argv)

    companies = JsonCompanyStore(args.seed).all()
    if args.dry_run:
        for c in companies:
            print(f"  {c.company_id:<20s}  {c.sector:<22s}  {c.name}")
        print(f"[dry-run] {len(companies)} companies parsed from {args.seed}")
        return 0

    store = MongoCompanyStore(uri=args.mongo_uri, db_name=args.mongo_db)
    n = store.upsert_many(companies)
    print(f"[seed_companies] upserted {n} companies into "
          f"{store._db_name}.{store._collection_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
