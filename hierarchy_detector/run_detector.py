"""
CLI entry point for the Document Hierarchy Detector (Step 2).

Usage
─────
  # Use the combined JSON from Step 1:
  python run_detector.py --input output/json/all_pages.json

  # Or point to the JSON directory:
  python run_detector.py --input output/json/

  # Full options:
  python run_detector.py \\
      --input  output/json/all_pages.json \\
      --output hierarchy_detector/output/ \\
      --model  llama3.2 \\
      --host   http://localhost:11434 \\
      --verbose

Output files
────────────
  <output>/hierarchy.json   — full tree as JSON
  <output>/outline.txt      — human-readable indented outline
"""

from __future__ import annotations

import argparse
import sys

from hierarchy_detector.detector import HierarchyDetector
from hierarchy_detector.tree_builder import tree_to_outline


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hierarchy_detector",
        description="Document Hierarchy Detector — Step 2 of PageIndex Vectorless RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--input",
        required=True,
        metavar="PATH",
        help="Path to all_pages.json OR directory containing page_NNN.json files.",
    )
    p.add_argument(
        "--output",
        default="hierarchy_detector/output",
        metavar="DIR",
        help="Directory for hierarchy.json and outline.txt (default: hierarchy_detector/output/).",
    )
    p.add_argument(
        "--model",
        default="qwen2.5:3b",
        metavar="MODEL",
        help="Ollama model name (default: qwen2.5:3b). Run 'ollama list' to see available models.",
    )
    p.add_argument(
        "--host",
        default="http://localhost:11434",
        metavar="URL",
        help="Ollama server URL (default: http://localhost:11434).",
    )
    p.add_argument(
        "--timeout",
        type=int,
        default=120,
        metavar="SEC",
        help="Seconds to wait for Ollama response (default: 120).",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed progress and stats.",
    )
    p.add_argument(
        "--print-outline",
        action="store_true",
        dest="print_outline",
        help="Print the document outline to stdout after detection.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    try:
        detector = HierarchyDetector(
            ollama_model=args.model,
            ollama_host=args.host,
            ollama_timeout=args.timeout,
        )
        root = detector.detect(
            input_path=args.input,
            output_dir=args.output,
            verbose=args.verbose,
        )
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1

    if args.print_outline:
        print("\n" + "═" * 60)
        print("DOCUMENT OUTLINE")
        print("═" * 60)
        print(tree_to_outline(root))
        print("═" * 60)

    print(
        f"\n[Done]  hierarchy.json → {args.output}/hierarchy.json\n"
        f"        outline.txt    → {args.output}/outline.txt"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
