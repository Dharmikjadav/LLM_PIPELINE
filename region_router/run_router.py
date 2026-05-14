"""
CLI entry point for the region-routing layer.

Quick start
───────────
After running ``run_pipeline.py`` (which produces pdf_parser, table_engine,
and vision_engine outputs), invoke the router to add the structured
region JSONs::

    python -m region_router.run_router \\
        --pdf input.pdf \\
        --output output \\
        --tables-dir table_engine/output \\
        --vision-dir vision_engine/output \\
        --verbose

Outputs
───────
  <output>/regions/page_NNN.json          one per page
  <output>/regions/_regions_index.json    corpus index

The CLI is also useful for debugging a single page:

    python -m region_router.run_router --pdf input.pdf --pages 22 --output out
"""

from __future__ import annotations

import argparse
import sys

from region_router.router import build_default_router


def main() -> int:
    p = argparse.ArgumentParser(
        description="Layout detection + region routing for the PageIndex pipeline.",
    )
    p.add_argument("--pdf",        required=True, help="Path to the source PDF.")
    p.add_argument("--output",     required=True,
                   help="Run output directory (regions/ is created underneath).")
    p.add_argument("--pages-dir",  default=None,
                   help="pdf_parser output directory (for text + classification).")
    p.add_argument("--tables-dir", default=None,
                   help="table_engine output directory.")
    p.add_argument("--vision-dir", default=None,
                   help="vision_engine output directory.")
    p.add_argument("--pages",      default=None,
                   help="Comma-separated 1-based page list. Default = all pages.")
    p.add_argument("--verbose",    action="store_true")

    args = p.parse_args()

    pages = None
    if args.pages:
        try:
            pages = [int(x) for x in args.pages.split(",") if x.strip()]
        except ValueError:
            print(f"--pages must be a comma-separated list of ints, got "
                  f"{args.pages!r}", file=sys.stderr)
            return 2

    router = build_default_router(
        output_dir=args.output,
        pages_dir=args.pages_dir,
        tables_dir=args.tables_dir,
        vision_dir=args.vision_dir,
        verbose=args.verbose,
    )

    results = router.process_pdf(args.pdf, pages=pages)
    print(f"region_router: processed {len(results)} page(s) → "
          f"{router._regions_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
