"""
One-shot migration: copy a filesystem corpus into MongoDB.

Usage
─────
    pip install pymongo
    set MONGO_URI=mongodb://localhost:27017
    set MONGO_DB=pageindex

    python migrate_to_mongo.py --src corpus
    python migrate_to_mongo.py --src output                   # legacy single-doc
    python migrate_to_mongo.py --src corpus --dry-run         # preview only
    python migrate_to_mongo.py --src corpus --collection files

After migration, point the pipeline at MongoDB by setting
``STORAGE_BACKEND=mongodb`` (the rest of the code stays unchanged).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _walk_json_files(root: str):
    for dirpath, _dirnames, filenames in os.walk(root):
        for f in filenames:
            if f.endswith(".json"):
                yield os.path.join(dirpath, f)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="migrate_to_mongo",
        description="Copy a filesystem corpus into MongoDB.",
    )
    ap.add_argument("--src", required=True,
                    help="Source directory (e.g. 'corpus' or 'output').")
    ap.add_argument("--collection", default="files",
                    help="Mongo collection name (default: files).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print what would be copied; don't connect to Mongo.")
    args = ap.parse_args(argv)

    if not os.path.isdir(args.src):
        print(f"[ERROR] Source dir not found: {args.src}", file=sys.stderr)
        return 1

    # Discover files first (cheap, no Mongo dependency yet).
    files = list(_walk_json_files(args.src))
    print(f"Found {len(files)} JSON file(s) under {args.src}/")

    if args.dry_run:
        for f in files[:20]:
            print(f"  + {f}")
        if len(files) > 20:
            print(f"  + ... and {len(files) - 20} more")
        print("(dry-run: nothing copied)")
        return 0

    # Connect — only now, so failures are localised.
    try:
        from lib.mongo_storage import MongoStorage  # noqa: PLC0415
    except ImportError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    store = MongoStorage(collection=args.collection)
    try:
        store._ensure_conn()
    except Exception as exc:
        print(f"[ERROR] Could not reach Mongo: {exc}", file=sys.stderr)
        print(f"        Set MONGO_URI / MONGO_DB env vars (current: "
              f"{store._uri!r} / {store._db_name!r})", file=sys.stderr)
        return 3

    n_ok, n_skip = 0, 0
    for fpath in files:
        try:
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            print(f"  - skipped {fpath}: {exc}", file=sys.stderr)
            n_skip += 1
            continue
        store.write_json(fpath, data)
        n_ok += 1
        if n_ok % 100 == 0:
            print(f"  ... migrated {n_ok}")

    print(f"\nDone. {n_ok} file(s) copied to Mongo "
          f"(skipped {n_skip}). Collection: {args.collection}")
    print("Now run the pipeline with:  set STORAGE_BACKEND=mongodb")
    return 0


if __name__ == "__main__":
    sys.exit(main())
