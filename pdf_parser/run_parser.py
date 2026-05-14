"""
CLI entry point for the PDF Parser Engine.

Usage
─────
    python run_parser.py --pdf path/to/file.pdf
    python run_parser.py --pdf path/to/file.pdf --output results/ --verbose

Outputs are written to:
    <output>/json/page_NNN.json   — one file per page
    <output>/json/all_pages.json  — all pages combined
    <output>/images/              — extracted page images
"""

from __future__ import annotations

import argparse
import sys
import time

from pdf_parser.parser import PDFParser


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pdf_parser",
        description="PDF Parser Engine — Step 1 of PageIndex Vectorless RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--pdf",
        required=True,
        metavar="PATH",
        help="Path to the input PDF file.",
    )
    p.add_argument(
        "--output",
        default="output",
        metavar="DIR",
        help="Root directory for JSON and image output (default: output/).",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-page extraction statistics.",
    )
    p.add_argument(
        "--keep-all-images",
        action="store_true",
        help="Disable the content-aware 'text image' filter and save every "
             "extracted image (logos, photos, signatures included).",
    )
    p.add_argument(
        "--no-images",
        action="store_true",
        help="Skip embedded-image extraction entirely. No PNGs are saved and "
             "no OCR is run. Vision engine still analyzes charts via "
             "rendered-page rendering, so chart data is still captured.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    start = time.perf_counter()

    try:
        parser = PDFParser()
        pages = parser.parse(
            pdf_path=args.pdf,
            output_dir=args.output,
            verbose=args.verbose,
            filter_non_text_images=not args.keep_all_images,
            extract_embedded_images=not args.no_images,
        )
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] Unexpected failure: {exc}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1

    elapsed = time.perf_counter() - start
    print(
        f"\n[Done] Parsed {len(pages)} pages in {elapsed:.2f}s  "
        f"({elapsed / max(len(pages), 1):.3f}s/page)\n"
        f"       JSON  → {args.output}/json/\n"
        f"       Images → {args.output}/images/"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
