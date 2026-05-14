"""
CLI entry point for the Table Intelligence Engine (Step 7).

Usage
─────
  # All pages:
  python -m table_engine.run_engine \\
      --pdf path/to/report.pdf \\
      --output table_engine/output/ \\
      --verbose

  # Specific pages:
  python -m table_engine.run_engine \\
      --pdf report.pdf \\
      --pages 10,11,12,69 \\
      --verbose

  # Print extracted tables to terminal:
  python -m table_engine.run_engine \\
      --pdf report.pdf \\
      --pages 12 \\
      --print-tables

  # Compact JSON output only:
  python -m table_engine.run_engine \\
      --pdf report.pdf \\
      --print-tables --compact
"""

from __future__ import annotations

import argparse
import json
import sys

from table_engine.engine import TableEngine


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="table_engine",
        description="Table Intelligence Engine — Step 7 of PageIndex Vectorless RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--pdf", "-p", required=True, metavar="FILE",
        help="Path to the source PDF file.",
    )
    p.add_argument(
        "--pages", metavar="LIST",
        help="Comma-separated 1-based page numbers (e.g. 10,11,69). "
             "Omit to process all pages.",
    )
    p.add_argument(
        "--output", "-o", default="table_engine/output", metavar="DIR",
        help="Output directory for JSON files (default: table_engine/output).",
    )
    p.add_argument(
        "--verbose", "-v", action="store_true",
        help="Print per-page progress to stdout.",
    )
    p.add_argument(
        "--print-tables", action="store_true", dest="print_tables",
        help="Print a summary of every extracted table to stdout.",
    )
    p.add_argument(
        "--print-json", action="store_true", dest="print_json",
        help="Print all tables as JSON to stdout.",
    )
    p.add_argument(
        "--compact", action="store_true",
        help="Use compact JSON (no indentation). Requires --print-json.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    # Parse page list.
    pages: list[int] | None = None
    if args.pages:
        try:
            pages = [int(p.strip()) for p in args.pages.split(",") if p.strip()]
        except ValueError:
            print(f"[ERROR] --pages must be comma-separated integers, got: {args.pages}",
                  file=sys.stderr)
            return 1

    engine = TableEngine()

    try:
        tables = engine.extract(
            pdf_path=args.pdf,
            pages=pages,
            output_dir=args.output,
            verbose=args.verbose,
        )
    except FileNotFoundError:
        print(f"[ERROR] PDF not found: {args.pdf}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1

    # ── Output ────────────────────────────────────────────────────────────────

    if args.print_json:
        indent = None if args.compact else 2
        data = {
            "total_tables": len(tables),
            "tables": [t.to_dict() for t in tables],
        }
        print(json.dumps(data, ensure_ascii=False, indent=indent))

    elif args.print_tables:
        print(f"\nExtracted {len(tables)} table(s):\n")
        for t in tables:
            print(f"  [{t.table_id}] p.{t.page_number} | {t.extraction_method} "
                  f"| conf={t.confidence:.2f} | {len(t.rows)} rows × {len(t.headers)} cols")
            if t.title:
                print(f"    Title: {t.title}")
            if t.units:
                print(f"    Units: {t.units}")
            if t.headers:
                print(f"    Headers: {t.headers}")
            if t.rows:
                # Print up to 3 sample rows.
                for row in t.rows[:3]:
                    print(f"      {row}")
                if len(t.rows) > 3:
                    print(f"      ... ({len(t.rows) - 3} more rows)")
            print()

    else:
        # Brief summary.
        print(f"\nDone. {len(tables)} table(s) extracted → {args.output}/json/")
        if tables:
            for t in tables:
                print(f"  {t.table_id}  p.{t.page_number}  "
                      f"{t.extraction_method}  "
                      f"{len(t.rows)}r × {len(t.headers)}c  "
                      f"conf={t.confidence:.2f}  {t.title or '(no title)'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
