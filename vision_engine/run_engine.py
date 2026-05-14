"""
CLI entry point for the Vision Understanding Engine (Step 8).

Usage
─────
  # Render full PDF pages as bitmaps — captures vector charts/donut charts:
  python -m vision_engine.run_engine \\
      --pdf path/to/report.pdf --render \\
      --pages 22,23 \\
      --model llava --output vision_engine/output/ --verbose

  # Render ALL pages (full document scan):
  python -m vision_engine.run_engine \\
      --pdf path/to/report.pdf --render \\
      --model llava --output vision_engine/output/ --verbose

  # Auto-detect visual pages only — fastest sweep for long PDFs:
  python -m vision_engine.run_engine \\
      --pdf path/to/report.pdf --render --auto \\
      --pages-dir output \\
      --model qwen2.5vl:7b --verbose

  # From pdf_parser all_pages.json (only embedded raster images):
  python -m vision_engine.run_engine \\
      --input output/json/all_pages.json \\
      --output vision_engine/output/ --verbose

  # From PDF directly (embedded images only, no render):
  python -m vision_engine.run_engine \\
      --pdf path/to/report.pdf \\
      --pages 22,23,69 \\
      --model llava --verbose --print-analysis

  # Rule-based + OCR only (no Ollama):
  python -m vision_engine.run_engine \\
      --pdf report.pdf --render --no-llm --verbose

  # Analyse a single image file:
  python -m vision_engine.run_engine \\
      --image path/to/chart.png \\
      --verbose --print-analysis

  # Ask a question about a single image:
  python -m vision_engine.run_engine \\
      --image path/to/chart.png \\
      --query "Which region had highest growth?"

  # Print full JSON output:
  python -m vision_engine.run_engine \\
      --pdf report.pdf --render --pages 22 --print-json
"""

from __future__ import annotations

import argparse
import json
import sys

from vision_engine.engine import VisionEngine


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vision_engine",
        description="Vision Understanding Engine — Step 8 of PageIndex Vectorless RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Source (mutually exclusive group).
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--input", "-i", metavar="FILE",
        help="Path to all_pages.json from pdf_parser output (embedded images only).",
    )
    src.add_argument(
        "--pdf", "-p", metavar="FILE",
        help="Path to the source PDF (use with --render for vector charts).",
    )
    src.add_argument(
        "--image", metavar="FILE",
        help="Path to a single image file to analyse.",
    )

    p.add_argument(
        "--render", action="store_true",
        help="Render full PDF pages as bitmaps before analysing. "
             "Required for vector graphics (donut charts, bar charts drawn as vectors). "
             "Only applies when --pdf is used.",
    )
    p.add_argument(
        "--pages", metavar="LIST",
        help="Comma-separated 1-based page numbers (e.g. 22,23,69). "
             "Omit to process all pages. Ignored when --auto is set.",
    )
    p.add_argument(
        "--auto", action="store_true",
        help="With --render: process only pages flagged by "
             "visual_density.detect_visual_pages (charts + embedded images + "
             "vector-rich layouts). Skips pure-text pages. Region-aware: "
             "dashboard pages stay on full-page render, multi-chart pages "
             "get individual region crops via region_extractor. Massively "
             "faster than --render alone on long text-dominant documents.",
    )
    p.add_argument(
        "--pages-dir", default=None, metavar="DIR",
        help="pdf_parser output dir (e.g. 'output'). When provided alongside "
             "--auto: enables the textless-page filter (skips decorative "
             "photos) and lets region_extractor reuse already-extracted "
             "embedded-image bboxes for free. Optional but recommended.",
    )
    p.add_argument(
        "--use-pp-structure", action="store_true",
        help="With --auto: also call PP-Structure as a recall booster for "
             "region detection (adds ~500 ms - 1 s per page; usually only "
             "needed when --pages-dir bboxes + drawing clusters miss real "
             "charts). Requires paddleocr installed.",
    )
    p.add_argument(
        "--output", "-o", default="vision_engine/output", metavar="DIR",
        help="Output directory for JSON results (default: vision_engine/output).",
    )
    p.add_argument(
        "--model", default="moondream", metavar="MODEL",
        help="Ollama vision model name (default: moondream). "
             "Options: moondream, llava, qwen2.5vl, phi3, llama3.2-vision.",
    )
    p.add_argument(
        "--host", default="http://localhost:11434", metavar="URL",
        help="Ollama server URL (default: http://localhost:11434).",
    )
    p.add_argument(
        "--timeout", type=int, default=120, metavar="SEC",
        help="Seconds per image for Ollama call (default: 120).",
    )
    p.add_argument(
        "--no-llm", action="store_true", dest="no_llm",
        help="Skip Ollama — use OCR + rule-based mode only (fast, offline).",
    )
    p.add_argument(
        "--query", "-q", metavar="TEXT",
        help="Ask a specific question about --image (requires Ollama).",
    )
    p.add_argument(
        "--verbose", "-v", action="store_true",
        help="Print per-image progress to stdout.",
    )
    p.add_argument(
        "--print-analysis", action="store_true", dest="print_analysis",
        help="Print a formatted summary of every analysis to stdout.",
    )
    p.add_argument(
        "--print-json", action="store_true", dest="print_json",
        help="Print all analyses as compact JSON to stdout.",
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

    engine = VisionEngine(
        model=args.model,
        host=args.host,
        timeout=args.timeout,
        use_llm=not args.no_llm,
    )

    # ── Single image + optional query ─────────────────────────────────────────
    if args.image:
        if args.query:
            answer = engine.ask(args.image, args.query)
            if answer:
                print(f"\nAnswer: {answer}")
            else:
                print("[INFO] Ollama unavailable — cannot answer query.", file=sys.stderr)
            return 0

        analysis = engine.analyze_single(
            image_path=args.image,
            verbose=args.verbose,
        )
        if analysis is None:
            print("[INFO] Image is too small or failed to analyse.", file=sys.stderr)
            return 1
        _print_analysis([analysis], args)
        return 0

    # ── PDF render mode — captures vector charts ──────────────────────────────
    if args.pdf and args.render:
        try:
            if args.auto:
                if args.verbose:
                    print("[VisionEngine] Using auto-detect render mode "
                          "(visual-page filter + region-aware analysis).")
                analyses = engine.analyze_pdf_auto(
                    pdf_path=args.pdf,
                    output_dir=args.output,
                    pages_dir=args.pages_dir,
                    verbose=args.verbose,
                    use_pp_structure=args.use_pp_structure,
                )
            else:
                if args.verbose:
                    print("[VisionEngine] Using page-render mode "
                          "(captures vector graphics).")
                analyses = engine.analyze_pdf_rendered(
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
        _print_analysis(analyses, args)
        return 0

    # ── Document-level analysis (embedded images) ─────────────────────────────
    source = args.input or args.pdf
    if not source:
        print("[ERROR] Provide --input, --pdf, or --image.", file=sys.stderr)
        return 1

    try:
        analyses = engine.analyze(
            source=source,
            pages=pages,
            output_dir=args.output,
            verbose=args.verbose,
        )
    except FileNotFoundError:
        print(f"[ERROR] File not found: {source}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1

    _print_analysis(analyses, args)
    return 0


def _print_analysis(analyses: list, args: argparse.Namespace) -> None:
    if args.print_json:
        indent = None if args.compact else 2
        data = {
            "total_images": len(analyses),
            "images": [a.to_dict() for a in analyses],
        }
        print(json.dumps(data, ensure_ascii=False, indent=indent))

    elif args.print_analysis:
        print(f"\nAnalysed {len(analyses)} image(s):\n")
        for a in analyses:
            print(f"  [{a.image_id}] p.{a.page_number} | {a.visual_type} "
                  f"| conf={a.confidence:.2f} | {a.analysis_method}")
            if a.title:
                print(f"    Title:    {a.title}")
            if a.summary:
                snippet = a.summary[:120].replace("\n", " ")
                print(f"    Summary:  {snippet}...")
            if a.key_values:
                print(f"    Values:   {a.key_values[:8]}")
            if a.insights:
                for ins in a.insights[:3]:
                    print(f"    Insight:  {ins}")
            print()

    else:
        print(f"\nDone. {len(analyses)} image(s) analysed → {getattr(args, 'output', 'output')}/json/")
        for a in analyses:
            print(f"  {a.image_id}  p.{a.page_number}  "
                  f"{a.visual_type:<14}  conf={a.confidence:.2f}  "
                  f"{a.analysis_method}  {a.title or '(no title)'}")


if __name__ == "__main__":
    sys.exit(main())
