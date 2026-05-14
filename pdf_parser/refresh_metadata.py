"""
Re-extract structured metadata fields (CIN, Scrip Code, Chairman, …) from
existing per-page JSONs without re-parsing the PDF.

Why this exists
───────────────
The metadata extractor was added after some users had already indexed
their PDFs. Re-running ``run_pipeline.py`` would rebuild everything
(slow). This tool just walks ``output/json/page_*.json``, runs
``extract_metadata_fields(page['raw_text'])`` on each, and writes the
result back into ``page['metadata']['fields']``. Takes seconds.

Usage
─────
    :: Single-doc layout (legacy)
    python -m pdf_parser.refresh_metadata --output output

    :: Multi-doc corpus
    python -m pdf_parser.refresh_metadata --corpus-dir corpus
    python -m pdf_parser.refresh_metadata --corpus-dir corpus --doc sun_pharma_2021

After running, the metadata fast-path in ``query.py`` works for queries
like "What is the CIN?" / "Give me Chairman name" without an LLM call.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

from pdf_parser.extractors.metadata_extractor import extract_metadata_fields


def _refresh_one_page(path: str) -> tuple[bool, dict[str, str]]:
    """Re-run extraction on a single page JSON. Returns (changed, fields)."""
    try:
        with open(path, encoding="utf-8") as f:
            page = json.load(f)
    except Exception as exc:
        print(f"  [skip] {path}: {exc}", file=sys.stderr)
        return False, {}

    text = page.get("raw_text") or ""
    if not text.strip():
        return False, {}

    new_fields = extract_metadata_fields(text)
    if not new_fields:
        return False, {}

    metadata = page.setdefault("metadata", {})
    existing = metadata.get("fields") or {}
    # Merge — new extraction wins, preserve any keys the user added manually.
    merged = {**existing, **new_fields}
    if merged == existing:
        return False, new_fields

    metadata["fields"] = merged
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(page, f, ensure_ascii=False, indent=2)
        return True, new_fields
    except Exception as exc:
        print(f"  [skip-write] {path}: {exc}", file=sys.stderr)
        return False, new_fields


def _refresh_pages_dir(pages_dir: str, verbose: bool = False) -> dict[str, int]:
    """Walk ``<pages_dir>/json/page_*.json`` and refresh each."""
    json_dir = os.path.join(pages_dir, "json")
    paths = sorted(glob.glob(os.path.join(json_dir, "page_*.json")))
    if not paths:
        print(f"  [warn] no page_*.json files under {json_dir}", file=sys.stderr)
        return {"pages": 0, "updated": 0, "fields": 0}

    aggregate: dict[str, str] = {}
    n_updated = 0
    for path in paths:
        changed, fields = _refresh_one_page(path)
        if changed:
            n_updated += 1
            if verbose:
                preview = ", ".join(f"{k}={v[:30]}" for k, v in fields.items())
                print(f"    {os.path.basename(path):<20} +{len(fields)} field(s)  {preview}")
        for k, v in fields.items():
            aggregate.setdefault(k, v)

    if aggregate:
        print(f"  Aggregated fields across the document:")
        for k, v in sorted(aggregate.items()):
            v_str = (v[:60] + "…") if len(v) > 60 else v
            print(f"    {k:<24} {v_str}")
    else:
        print("  (no metadata fields detected anywhere — patterns may need updates)")

    return {"pages": len(paths), "updated": n_updated, "fields": len(aggregate)}


def _refresh_corpus(corpus_dir: str, only_doc: str | None, verbose: bool) -> int:
    """Refresh every doc in the corpus (or a single one if --doc given)."""
    from lib.corpus import load_corpus, build_document_from_outputs, upsert_document

    corpus = load_corpus(corpus_dir)
    if not corpus.documents:
        print(f"[ERROR] No documents in corpus '{corpus_dir}'", file=sys.stderr)
        return 1

    targets = [d for d in corpus if not only_doc or d.doc_id == only_doc]
    if not targets:
        print(f"[ERROR] No doc matching --doc {only_doc!r}", file=sys.stderr)
        return 1

    for doc in targets:
        print(f"\n[{doc.doc_id}]  {doc.paths.pages_dir}")
        stats = _refresh_pages_dir(doc.paths.pages_dir, verbose=verbose)
        print(f"  → updated {stats['updated']}/{stats['pages']} pages, "
              f"{stats['fields']} distinct fields")

        # Re-aggregate into the corpus registry so multi-doc lookups see them.
        try:
            refreshed = build_document_from_outputs(
                doc_id=doc.doc_id,
                source_pdf=doc.source_pdf,
                corpus_dir=corpus_dir,
            )
            upsert_document(corpus_dir, refreshed)
        except Exception as exc:
            print(f"  [warn] couldn't update corpus index: {exc}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="refresh_metadata",
        description="Re-extract metadata fields from existing pdf_parser JSONs "
                    "(no PDF re-parsing). Fast — seconds, not minutes.",
    )
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--output", metavar="DIR",
                   help="Single-doc pdf_parser output dir (e.g. 'output').")
    g.add_argument("--corpus-dir", metavar="DIR",
                   help="Multi-doc corpus dir; refreshes every doc.")
    ap.add_argument("--doc", default=None, metavar="ID",
                    help="(corpus mode only) refresh just one doc by doc_id.")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args(argv)

    if args.corpus_dir:
        return _refresh_corpus(args.corpus_dir, args.doc, args.verbose)

    print(f"Refreshing metadata under {args.output}/")
    stats = _refresh_pages_dir(args.output, verbose=args.verbose)
    print(f"\nDone. Updated {stats['updated']}/{stats['pages']} page(s); "
          f"{stats['fields']} distinct field(s) found.")
    print("\nTry now: python query.py --query \"Give me Chairman name\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
