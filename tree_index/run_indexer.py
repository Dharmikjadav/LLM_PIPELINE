"""
CLI entry point for the Tree Index Builder (Step 3).

Usage
─────
  # Minimal — just hierarchy.json:
  python run_indexer.py --hierarchy hierarchy_detector/output/hierarchy.json

  # Full — with Step-1 pages for richer summaries:
  python run_indexer.py \\
      --hierarchy hierarchy_detector/output/hierarchy.json \\
      --pages     output/json/all_pages.json \\
      --output    tree_index/output/ \\
      --model     llama3.2 \\
      --verbose

  # Skip LLM summarisation (uses text snippets, very fast):
  python run_indexer.py \\
      --hierarchy hierarchy_detector/output/hierarchy.json \\
      --no-summary \\
      --verbose

Output
──────
  tree_index/output/tree_index.json   ← PageIndex-style tree
  tree_index/output/outline.txt       ← human-readable outline
"""

from __future__ import annotations

import argparse
import sys

from tree_index.indexer import TreeIndexer


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tree_indexer",
        description="Tree Index Builder — Step 3 of PageIndex Vectorless RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--hierarchy",
        required=True,
        metavar="PATH",
        help="Path to hierarchy.json produced by Step 2.",
    )
    p.add_argument(
        "--pages",
        default=None,
        metavar="PATH",
        help="Path to all_pages.json or page JSON directory from Step 1 "
             "(optional — enriches summaries with full page text).",
    )
    p.add_argument(
        "--output",
        default="tree_index/output",
        metavar="DIR",
        help="Output directory (default: tree_index/output/).",
    )
    p.add_argument(
        "--model",
        default="qwen2.5:3b",
        metavar="MODEL",
        help="Ollama model for summarisation (default: qwen2.5:3b).",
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
        default=60,
        metavar="SEC",
        help="Seconds to wait per Ollama summarisation call (default: 60).",
    )
    p.add_argument(
        "--no-summary",
        action="store_true",
        dest="no_summary",
        help="Skip LLM summarisation — use text snippets as summaries (fast).",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed progress.",
    )
    p.add_argument(
        "--print-outline",
        action="store_true",
        dest="print_outline",
        help="Print the tree outline to stdout after indexing.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    try:
        indexer = TreeIndexer(
            ollama_model=args.model,
            ollama_host=args.host,
            ollama_timeout=args.timeout,
            summarize=not args.no_summary,
        )
        top_nodes = indexer.build(
            hierarchy_path=args.hierarchy,
            pages_path=args.pages,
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
        print("\n" + "═" * 65)
        print("TREE INDEX OUTLINE")
        print("═" * 65)
        for node in top_nodes:
            print(node.to_outline(indent=0))
        print("═" * 65)

    print(
        f"\n[Done]  tree_index.json → {args.output}/tree_index.json\n"
        f"        outline.txt     → {args.output}/outline.txt"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
