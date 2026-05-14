"""
List and inspect every document in a corpus.

Usage
─────
    python corpus_inspect.py                            # summary table
    python corpus_inspect.py --corpus-dir corpus
    python corpus_inspect.py --doc sun_pharma_2021      # detail one doc
    python corpus_inspect.py --fields                   # show all metadata fields
    python corpus_inspect.py --grep "covid"             # find docs by keyword
"""

from __future__ import annotations

import argparse
import os
import sys

# Force UTF-8 stdout for Windows cp1252 consoles.
try:  # pragma: no cover
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from lib.corpus import load_corpus, select_documents


def _print_summary_table(corpus, grep: str | None = None) -> None:
    docs = corpus.documents
    if grep:
        g = grep.lower()
        docs = [d for d in docs if g in d.title.lower() or g in d.summary_text.lower()]

    if not docs:
        print("(no documents)" if not grep else f"(no docs match grep '{grep}')")
        return

    print(f"\nCorpus: {corpus.corpus_dir}  —  {len(docs)} document(s)")
    print()
    hdr = f"  {'doc_id':<28}  {'pages':>5}  {'title':<40}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for d in docs:
        title = d.title[:38] + ("…" if len(d.title) > 38 else "")
        print(f"  {d.doc_id:<28}  {d.total_pages:>5}  {title:<40}")


def _print_one_doc(corpus, doc_id: str) -> int:
    doc = corpus.by_id(doc_id)
    if not doc:
        print(f"[ERROR] No document {doc_id!r} in corpus", file=sys.stderr)
        return 1
    print(f"\nDocument: {doc.doc_id}")
    print(f"  title:        {doc.title}")
    print(f"  source_pdf:   {doc.source_pdf}")
    print(f"  total_pages:  {doc.total_pages}")
    print(f"  root:         {doc.paths.root}")
    print(f"  tree:         {doc.paths.tree_path}")
    print(f"  pages_dir:    {doc.paths.pages_dir}")
    print(f"  tables_dir:   {doc.paths.tables_dir}")
    print(f"  images_dir:   {doc.paths.images_dir}")
    fields = (doc.metadata or {}).get("aggregated_fields") or {}
    if fields:
        print("\n  metadata fields:")
        for k, v in fields.items():
            v_str = (v[:60] + "…") if len(v) > 60 else v
            print(f"    {k:<22}  {v_str}")
    if doc.summary_text:
        print("\n  top-level summary text (first 400 chars):")
        snippet = doc.summary_text.replace("\n", " | ")[:400]
        print(f"    {snippet}{'…' if len(doc.summary_text) > 400 else ''}")
    return 0


def _print_all_fields(corpus) -> None:
    print(f"\nMetadata fields across {len(corpus)} document(s):\n")
    by_field: dict[str, list[tuple[str, str]]] = {}
    for doc in corpus.documents:
        fields = (doc.metadata or {}).get("aggregated_fields") or {}
        for k, v in fields.items():
            by_field.setdefault(k, []).append((doc.doc_id, str(v)))
    if not by_field:
        print("  (no metadata fields extracted)")
        return
    for field, hits in sorted(by_field.items()):
        print(f"  {field}:")
        for doc_id, value in hits:
            v_str = (value[:60] + "…") if len(value) > 60 else value
            print(f"    {doc_id:<28} {v_str}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="corpus_inspect",
        description="Inspect a multi-document corpus built by run_pipeline.py.",
    )
    ap.add_argument("--corpus-dir", default="corpus",
                    help="Path to the corpus directory (default: corpus).")
    ap.add_argument("--doc", default=None, metavar="ID",
                    help="Show detail of a single doc (by doc_id).")
    ap.add_argument("--fields", action="store_true",
                    help="Show all metadata fields across the corpus.")
    ap.add_argument("--grep", default=None, metavar="TERM",
                    help="Filter the summary table by title/summary keyword.")
    ap.add_argument("--query", default=None, metavar="TEXT",
                    help="Show the document-selection ranking for a sample query.")
    args = ap.parse_args(argv)

    if not os.path.isdir(args.corpus_dir):
        print(f"[ERROR] Corpus dir not found: {args.corpus_dir}", file=sys.stderr)
        print(f"        Build one with: python run_pipeline.py --corpus-dir "
              f"{args.corpus_dir} --pdf_path your.pdf", file=sys.stderr)
        return 1

    corpus = load_corpus(args.corpus_dir)

    if args.doc:
        return _print_one_doc(corpus, args.doc)

    if args.fields:
        _print_all_fields(corpus)
        return 0

    if args.query:
        selected = select_documents(args.query, corpus, top_k=5)
        print(f"\nDocument selection for query: {args.query!r}\n")
        for d in selected:
            print(f"  - {d.doc_id:<28}  '{d.title[:50]}'")
        return 0

    _print_summary_table(corpus, grep=args.grep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
