"""
CLI entry point for the Final QA Engine (Steps 9 + 10).

Usage
─────
  # From tree_search result JSON:
  python -m qa_engine.run_qa \\
      --result tree_search/output/result.json \\
      --model llama3.2:3b --verbose

  # Full pipeline (Steps 4+5+9+10) in one command:
  python -m qa_engine.run_qa \\
      --query "What was Asia revenue growth in 2024?" \\
      --tree  tree_index/output/tree_index.json \\
      --model llama3.2:3b --stream

  # With enriched page content from all pipeline outputs:
  python -m qa_engine.run_qa \\
      --result      tree_search/output/result.json \\
      --pages-dir   pdf_parser/output/ \\
      --tables-dir  table_engine/output/ \\
      --images-dir  vision_engine/output/ \\
      --verbose --print-json

  # Interactive REPL (multi-turn):
  python -m qa_engine.run_qa \\
      --interactive \\
      --tree  tree_index/output/tree_index.json \\
      --model llama3.2:3b --stream

  # From user-supplied retrieved_pages JSON:
  python -m qa_engine.run_qa \\
      --pages retrieved_pages.json \\
      --query "Compare Asia vs Europe revenue"

  # Rule-based / no-LLM mode:
  python -m qa_engine.run_qa --result result.json --no-llm
"""

from __future__ import annotations

import argparse
import json
import sys

from qa_engine.engine import QAEngine
from qa_engine.models.qa_request import QARequest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="qa_engine",
        description="Final QA Engine — Steps 9+10 of PageIndex Vectorless RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Input source.
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--result", metavar="FILE",
        help="Path to SearchResult JSON from tree_search.",
    )
    src.add_argument(
        "--pages", metavar="FILE",
        help="Path to a retrieved_pages JSON (user-supplied evidence).",
    )

    p.add_argument(
        "--query", "-q", metavar="TEXT",
        help="Natural language question. Required with --pages or for full pipeline.",
    )
    p.add_argument(
        "--tree", metavar="FILE",
        help="Path to tree_index.json — runs Steps 4+5+9+10 automatically.",
    )
    p.add_argument(
        "--intent", metavar="FILE",
        help="Path to QueryIntent JSON from query_engine (optional enrichment).",
    )
    # Content enrichment directories.
    p.add_argument("--pages-dir",  metavar="DIR", dest="pages_dir",
                   help="pdf_parser output dir for full page text.")
    p.add_argument("--tables-dir", metavar="DIR", dest="tables_dir",
                   help="table_engine output dir for table data.")
    p.add_argument("--images-dir", metavar="DIR", dest="images_dir",
                   help="vision_engine output dir for image analyses.")
    # Model settings.
    p.add_argument("--model", default="qwen3:8b", metavar="MODEL",
                   help="Ollama model (default: qwen3:8b).")
    p.add_argument("--host", default="http://localhost:11434", metavar="URL",
                   help="Ollama server URL.")
    p.add_argument("--timeout", type=int, default=90, metavar="SEC",
                   help="Seconds per Ollama call (default: 90).")
    p.add_argument("--no-llm", action="store_true", dest="no_llm",
                   help="Skip Ollama — return NOT_FOUND (useful for testing).")
    # Output mode.
    p.add_argument("--output-mode", default="text", metavar="MODE",
                   choices=["text", "json", "auto"], dest="output_mode",
                   help="Answer format: text (default), json, or auto.")
    p.add_argument("--stream", action="store_true",
                   help="Stream answer tokens to stdout in real-time.")
    p.add_argument("--print-json", action="store_true", dest="print_json",
                   help="Print full QAResponse as JSON.")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="Print pipeline progress.")
    p.add_argument("--interactive", action="store_true",
                   help="Enter interactive REPL mode (requires --tree).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    engine = QAEngine(
        model=args.model,
        host=args.host,
        timeout=args.timeout,
        use_llm=not args.no_llm,
    )

    if args.interactive:
        return _interactive_mode(args, engine)

    # ── Build input ────────────────────────────────────────────────────────────
    search_result: dict | None = None
    intent_dict:   dict | None = None
    request:       QARequest | None = None

    if args.intent:
        try:
            with open(args.intent, encoding="utf-8") as f:
                intent_dict = json.load(f)
        except Exception as exc:
            print(f"[ERROR] Cannot read intent file: {exc}", file=sys.stderr)
            return 1

    if args.result:
        try:
            with open(args.result, encoding="utf-8") as f:
                search_result = json.load(f)
        except Exception as exc:
            print(f"[ERROR] Cannot read result file: {exc}", file=sys.stderr)
            return 1

    elif args.pages:
        try:
            with open(args.pages, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            print(f"[ERROR] Cannot read pages file: {exc}", file=sys.stderr)
            return 1
        query = args.query or data.get("user_query", "")
        if not query:
            print("[ERROR] --query is required with --pages.", file=sys.stderr)
            return 1
        data["user_query"] = query
        data["output_mode"] = args.output_mode
        request = QARequest.from_dict(data)

    elif args.tree and args.query:
        # Full pipeline: run Steps 4+5 then QA.
        if args.verbose:
            print(f"[QAEngine] Running full pipeline for: {args.query}")
        try:
            search_result, intent_dict = _run_pipeline(
                args.query, args.tree, args.model, args.host,
                args.timeout, not args.no_llm, args.verbose,
            )
        except Exception as exc:
            print(f"[ERROR] Pipeline failed: {exc}", file=sys.stderr)
            if args.verbose:
                import traceback; traceback.print_exc()
            return 1
    else:
        print("[ERROR] Provide --result, --pages, or --query + --tree.", file=sys.stderr)
        return 1

    # ── Execute ────────────────────────────────────────────────────────────────
    if search_result and request is None:
        if args.stream:
            if args.verbose:
                print(f"[QAEngine] Streaming answer via {args.model} ...\n")
            response = engine.answer_from_search_result(
                search_result, intent_dict,
                stream=True,
                output_mode=args.output_mode,
                pages_dir=args.pages_dir,
                tables_dir=args.tables_dir,
                images_dir=args.images_dir,
                print_chunks=True,
            )
        else:
            response = engine.answer_from_search_result(
                search_result, intent_dict,
                output_mode=args.output_mode,
                pages_dir=args.pages_dir,
                tables_dir=args.tables_dir,
                images_dir=args.images_dir,
            )
    else:
        if request is None:
            print("[ERROR] Could not build a valid request.", file=sys.stderr)
            return 1
        if args.stream:
            response = engine.answer_streaming(
                request,
                pages_dir=args.pages_dir,
                tables_dir=args.tables_dir,
                images_dir=args.images_dir,
                print_chunks=True,
            )
        else:
            result = engine.answer(request)
            assert not isinstance(result, type((_ for _ in []))), \
                "Unexpected generator from non-stream call"
            response = result  # type: ignore[assignment]

    # ── Print output ───────────────────────────────────────────────────────────
    _print_response(response, args)
    return 0


def _print_response(response, args: argparse.Namespace) -> None:
    if args.print_json:
        print(json.dumps(response.to_dict(), ensure_ascii=False, indent=2))
    elif not args.stream:
        # Brief formatted output.
        print(f"\nQuery:      {response.query}")
        print(f"Answer:     {response.answer}")
        if response.sources:
            srcs = " | ".join(
                f"p.{s.page} {s.section} [{s.element}]".strip()
                for s in response.sources
            )
            print(f"Sources:    {srcs}")
        print(f"Confidence: {response.confidence:.2f}  [{response.model_used}]")
        if response.not_found:
            print("[INFO] Answer not found in retrieved evidence.")


def _run_pipeline(
    query: str,
    tree_path: str,
    model: str,
    host: str,
    timeout: int,
    use_llm: bool,
    verbose: bool,
) -> tuple[dict, dict | None]:
    """Run Steps 4+5 and return (search_result_dict, intent_dict)."""
    intent_dict: dict | None = None
    try:
        from query_engine.engine import QueryEngine  # noqa: PLC0415
        qe = QueryEngine(model=model, host=host, timeout=timeout, use_llm=use_llm)
        intent_obj = qe.analyze(query)
        intent_dict = intent_obj.to_dict()
        if verbose:
            print(f"[Step 4] Intent: {intent_dict.get('intent')} | "
                  f"topic: {intent_dict.get('main_topic')}")
    except ImportError:
        if verbose:
            print("[Step 4] query_engine not available — using minimal intent.")

    from tree_search.searcher import TreeSearcher  # noqa: PLC0415
    searcher = TreeSearcher(model=model, host=host, timeout=timeout, use_llm=use_llm)
    result = searcher.search(
        intent=intent_dict or {"original_query": query, "query": query},
        tree_path=tree_path,
        verbose=verbose,
    )
    if verbose:
        print(f"[Step 5] Found {len(result.selected_nodes)} node(s), "
              f"conf={result.confidence:.2f}")
    return result.to_dict(), intent_dict


def _interactive_mode(args: argparse.Namespace, engine: QAEngine) -> int:
    if not args.tree:
        print("[ERROR] --interactive requires --tree.", file=sys.stderr)
        return 1

    print("PageIndex QA — Interactive Mode (type 'exit' to quit)\n")
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query or query.lower() in ("exit", "quit", "q"):
            break
        try:
            search_result, intent_dict = _run_pipeline(
                query, args.tree, args.model, args.host,
                args.timeout, not args.no_llm, False,
            )
            if args.stream:
                print("Answer: ", end="", flush=True)
                response = engine.answer_from_search_result(
                    search_result, intent_dict,
                    stream=True, output_mode=args.output_mode,
                    pages_dir=args.pages_dir,
                    tables_dir=args.tables_dir,
                    images_dir=args.images_dir,
                    print_chunks=True,
                )
            else:
                response = engine.answer_from_search_result(
                    search_result, intent_dict,
                    output_mode=args.output_mode,
                    pages_dir=args.pages_dir,
                    tables_dir=args.tables_dir,
                    images_dir=args.images_dir,
                )
                print(f"Answer: {response.answer}")
            if response.sources:
                srcs = ", ".join(f"p.{s.page}" for s in response.sources)
                print(f"(Sources: {srcs} | conf: {response.confidence:.2f})")
            print()
        except Exception as exc:
            print(f"[ERROR] {exc}\n", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
