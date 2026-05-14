"""
CLI entry point for the Query Understanding Engine (Step 4).

Modes
─────
  Single query:
    python run_engine.py --query "What was revenue growth in Asia?"

  Rule-based only (instant, no Ollama):
    python run_engine.py --query "..." --no-llm

  Specific model:
    python run_engine.py --query "..." --model qwen2.5:3b

  Interactive REPL:
    python run_engine.py --interactive --model llama3.2

  Save output to file:
    python run_engine.py --query "..." --output intent.json
"""

from __future__ import annotations

import argparse
import json
import sys

from query_engine.engine import QueryEngine


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="query_engine",
        description="Query Understanding Engine — Step 4 of PageIndex Vectorless RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--query", "-q", metavar="TEXT",
                   help="The natural language query to analyse.")
    p.add_argument("--model", default="qwen2.5:3b", metavar="MODEL",
                   help="Ollama model name (default: qwen2.5:3b). "
                        "Also supports: llama3.2, phi3, llama3.")
    p.add_argument("--host", default="http://localhost:11434", metavar="URL",
                   help="Ollama server URL (default: http://localhost:11434).")
    p.add_argument("--timeout", type=int, default=60, metavar="SEC",
                   help="Seconds to wait for Ollama (default: 60).")
    p.add_argument("--no-llm", action="store_true", dest="no_llm",
                   help="Skip Ollama — use rule-based analysis only (instant).")
    p.add_argument("--interactive", "-i", action="store_true",
                   help="Start an interactive REPL for testing multiple queries.")
    p.add_argument("--output", "-o", metavar="FILE",
                   help="Save JSON output to this file.")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="Show metadata (model, latency, fallback status).")
    p.add_argument("--compact", action="store_true",
                   help="Print compact JSON (no indentation).")
    return p


def run_query(engine: QueryEngine, query: str, args: argparse.Namespace) -> int:
    """Analyse one query and print / save the result. Returns exit code."""
    if not query.strip():
        print("[ERROR] Empty query.", file=sys.stderr)
        return 1

    intent = engine.analyze(query)
    d = intent.to_dict()

    if not args.verbose:
        d.pop("metadata", None)

    indent = None if args.compact else 2
    output = json.dumps(d, ensure_ascii=False, indent=indent)

    print(output)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(output)
        print(f"\n[Saved] → {args.output}", file=sys.stderr)

    return 0


def interactive_loop(engine: QueryEngine, args: argparse.Namespace) -> None:
    """Run an interactive REPL for testing queries."""
    model_label = "rule-based" if args.no_llm else args.model
    print(f"\nQuery Understanding Engine — interactive mode [{model_label}]")
    print("Type a query and press Enter. Type 'exit' or Ctrl-C to quit.\n")

    while True:
        try:
            query = input("Query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit", "q"):
            break

        run_query(engine, query, args)
        print()


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if not args.query and not args.interactive:
        print("[ERROR] Provide --query or --interactive.", file=sys.stderr)
        build_arg_parser().print_help()
        return 1

    engine = QueryEngine(
        model=args.model,
        host=args.host,
        timeout=args.timeout,
        use_llm=not args.no_llm,
    )

    if args.interactive:
        interactive_loop(engine, args)
        return 0

    return run_query(engine, args.query, args)


if __name__ == "__main__":
    sys.exit(main())
