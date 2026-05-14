"""
CLI for the borderless-table engine.

Usage
─────

Reconstruct every borderless table in a PDF, using DocLayout-YOLO to
find regions when available, else falling back to whole-page::

    python -m borderless_engine.run_engine --pdf input.pdf --output borderless_engine/output --verbose

Reconstruct a SINGLE region whose bbox you already know
(coordinates in PDF points, top-left origin)::

    python -m borderless_engine.run_engine --pdf input.pdf --page 4 ^
        --region 55,90,540,640 --output out --verbose

Force OCR (scanned PDFs)::

    python -m borderless_engine.run_engine --pdf scan.pdf --prefer-ocr --verbose

Use PP-Structure instead of DocLayout-YOLO for region detection::

    python -m borderless_engine.run_engine --pdf input.pdf --finder pp_structure
"""

from __future__ import annotations

import argparse
import json
import sys

from borderless_engine import BorderlessPipeline


def _build_finders(name: str) -> list:
    name = (name or "auto").lower()
    finders: list = []
    if name in ("auto", "doclayout_yolo"):
        try:
            from borderless_engine import DocLayoutYOLOFinder
            finders.append(DocLayoutYOLOFinder())
        except ImportError as exc:
            print(f"[--] doclayout-yolo finder unavailable: {exc}",
                  file=sys.stderr)
    if name in ("auto", "pp_structure"):
        try:
            from borderless_engine import PPStructureFinder
            finders.append(PPStructureFinder())
        except ImportError as exc:
            print(f"[--] pp_structure finder unavailable: {exc}",
                  file=sys.stderr)
    return finders


def main() -> int:
    p = argparse.ArgumentParser(
        description="Coordinate-aware borderless-table reconstruction."
    )
    p.add_argument("--pdf", required=True, help="Path to source PDF.")
    p.add_argument("--output", default="borderless_engine/output",
                   help="Output directory (default: borderless_engine/output).")
    p.add_argument("--page", type=int, default=None,
                   help="Single 1-based page; default = every page.")
    p.add_argument("--pages", default=None,
                   help="Comma-separated 1-based page list.")
    p.add_argument("--region", default=None,
                   help="Explicit region bbox as 'x0,y0,x1,y1' "
                        "(requires --page). Skips region detection.")
    p.add_argument("--finder", default="auto",
                   choices=("auto", "doclayout_yolo", "pp_structure", "none"),
                   help="Region finder. 'none' = whole-page fallback only.")
    p.add_argument("--prefer-ocr", action="store_true",
                   help="Skip native text extraction; OCR every region.")
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args()

    finders = _build_finders(args.finder) if args.finder != "none" else []
    pipeline = BorderlessPipeline(
        finders=finders,
        prefer_ocr=args.prefer_ocr,
        output_dir=args.output,
        verbose=args.verbose,
    )

    if args.region:
        if args.page is None:
            print("--region requires --page.", file=sys.stderr)
            return 2
        try:
            bbox = [float(x) for x in args.region.split(",")]
            assert len(bbox) == 4
        except (AssertionError, ValueError):
            print("--region must be 'x0,y0,x1,y1' floats.", file=sys.stderr)
            return 2
        t = pipeline.reconstruct_region(args.pdf, args.page, bbox)
        if t is None:
            print("No table reconstructed.")
            return 1
        print(json.dumps(t.to_canonical(), indent=2))
        return 0

    pages: list[int] | None = None
    if args.page is not None:
        pages = [args.page]
    elif args.pages:
        try:
            pages = [int(x) for x in args.pages.split(",") if x.strip()]
        except ValueError:
            print(f"--pages must be ints; got {args.pages!r}", file=sys.stderr)
            return 2

    tables = pipeline.reconstruct_pdf(args.pdf, pages=pages, persist=True)
    print(f"borderless_engine: reconstructed {len(tables)} table(s) "
          f"-> {args.output}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
