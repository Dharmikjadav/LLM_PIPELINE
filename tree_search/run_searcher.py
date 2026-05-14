"""
CLI entry point for the Tree Search Retrieval Engine (Step 5).

Usage
─────
  # Search with a raw query (auto-builds minimal intent):
  python run_searcher.py \\
      --query "What was revenue growth in Asia?" \\
      --tree  hierarchy_detector/output/hierarchy.json

  # Search with a QueryIntent JSON from Step 4:
  python run_searcher.py \\
      --intent intent.json \\
      --tree   tree_index/output/tree_index.json \\
      --output tree_search/output/result.json \\
      --verbose

  # Full pipeline (Steps 4+5) in one command:
  python run_searcher.py \\
      --query  "Compare Asia vs Europe revenue" \\
      --tree   tree_index/output/tree_index.json \\
      --model  llama3.2 \\
      --verbose --print-result

  # Rule-based only (no Ollama):
  python run_searcher.py --query "..." --tree "..." --no-llm
"""

from __future__ import annotations

import argparse
import json
import sys

from tree_search.searcher import TreeSearcher
from tree_search.utils.loader import intent_from_query, load_query_intent


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tree_search",
        description="Tree Search Retrieval Engine — Step 5 of PageIndex Vectorless RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--query", "-q", metavar="TEXT",
                     help="Raw natural language query (builds minimal intent automatically).")
    src.add_argument("--intent", metavar="FILE",
                     help="Path to QueryIntent JSON from Step 4.")

    p.add_argument("--tree", required=True, metavar="FILE",
                   help="Path to tree_index.json (Step 3) or hierarchy.json (Step 2).")
    p.add_argument("--output", "-o", metavar="FILE",
                   help="Save SearchResult JSON to this file.")
    p.add_argument("--model", default="qwen2.5:3b", metavar="MODEL",
                   help="Ollama model (default: qwen2.5:3b). Also: llama3.2, phi3.")
    p.add_argument("--host", default="http://localhost:11434", metavar="URL",
                   help="Ollama server URL (default: http://localhost:11434).")
    p.add_argument("--timeout", type=int, default=45, metavar="SEC",
                   help="Seconds per Ollama call (default: 45).")
    p.add_argument("--no-llm", action="store_true", dest="no_llm",
                   help="Skip Ollama — use scorer-only mode (fast, offline).")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="Print detailed progress logs.")
    p.add_argument("--print-result", action="store_true", dest="print_result",
                   help="Pretty-print the full SearchResult JSON to stdout.")
    p.add_argument("--compact", action="store_true",
                   help="Print compact JSON (no indentation).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    # ── Load intent ────────────────────────────────────────────────────────────
    try:
        if args.intent:
            intent = load_query_intent(args.intent)
        else:
            # Quick intent: also run Step 4 if query_engine is available.
            try:
                from query_engine.engine import QueryEngine
                engine = QueryEngine(
                    model=args.model,
                    host=args.host,
                    timeout=args.timeout,
                    use_llm=not args.no_llm,
                )
                intent = engine.analyze(args.query).to_dict()
                if args.verbose:
                    print(f"[Step 4] Intent: topic={intent['main_topic']}, "
                          f"intent={intent['intent']}")
            except ImportError:
                # query_engine not available, build minimal intent.
                intent = intent_from_query(args.query)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    # ── Run search ─────────────────────────────────────────────────────────────
    searcher = TreeSearcher(
        model=args.model,
        host=args.host,
        timeout=args.timeout,
        use_llm=not args.no_llm,
    )

    try:
        result = searcher.search(
            intent=intent,
            tree_path=args.tree,
            output_path=args.output,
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

    # ── Print result ───────────────────────────────────────────────────────────
    if args.print_result:
        indent = None if args.compact else 2
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=indent))
    else:
        # Brief summary.
        d = result.to_dict()
        print(f"\nQuery:       {result.query}")
        print(f"Path:        {' → '.join(result.search_path) or '(none)'}")
        print(f"Pages:       {result.page_range['start']}–{result.page_range['end']}")
        print(f"Confidence:  {result.confidence:.3f}")
        print(f"Reasoning:   {result.reasoning}")
        print(f"\nSelected nodes ({len(result.selected_nodes)}):")
        for node in result.selected_nodes:
            print(f"  [{node.node_id}] {node.title}  "
                  f"(p.{node.start_page}–{node.end_page}, score={node.score:.3f})")
        if args.output:
            print(f"\nResult saved → {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
