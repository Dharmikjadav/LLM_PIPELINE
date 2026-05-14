"""
CLI for the LiteParse subprocess wrapper.

Quick start
───────────

  python -m liteparse_engine.run_engine --pdf input.pdf --verbose
  python -m liteparse_engine.run_engine --pdf input.pdf --output liteparse_engine/output --verbose
  python -m liteparse_engine.run_engine --pdf input.pdf --pages 1,2,5
  python -m liteparse_engine.run_engine --check-binary

Outputs
───────
  <output>/cache/<pdf_sig>/page_NNN.json     raw LiteParse per-page JSON
  <output>/_liteparse_index.json             corpus index
  prints a summary table to stdout

When the lit binary isn't installed, the CLI prints a clear install
hint and exits 2. Pipeline callers should test ``is_available()``
first to avoid that exit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from liteparse_engine import (
    binary_version,
    is_available,
    parse_result,
    run_liteparse,
)
from liteparse_engine import config


def cmd_check_binary() -> int:
    if is_available():
        version = binary_version()
        path = config.resolved_binary_path()
        print(f"[OK] lit binary found at {path}")
        if version:
            print(f"     version: {version}")
        return 0
    print("[--] lit binary NOT found")
    print("     install:  npm install -g liteparse")
    print("     OR set LITEPARSE_BIN to an absolute path")
    return 2


def cmd_parse(args: argparse.Namespace) -> int:
    if not is_available():
        print("LiteParse binary not found. Run with --check-binary for help.",
              file=sys.stderr)
        return 2

    pages = None
    if args.pages:
        try:
            pages = [int(p.strip()) for p in args.pages.split(",")
                     if p.strip()]
        except ValueError:
            print(f"--pages must be comma-separated ints; got {args.pages!r}",
                  file=sys.stderr)
            return 2

    result = run_liteparse(
        pdf_path   = args.pdf,
        output_dir = args.output,
        pages      = pages,
        verbose    = args.verbose,
    )

    if not result.ok():
        print(f"liteparse failed: status={result.status} error={result.error}",
              file=sys.stderr)
        if result.stderr_tail:
            print(f"stderr tail:\n{result.stderr_tail}", file=sys.stderr)
        return 1

    pages_parsed = parse_result(result)
    n_pages = len(pages_parsed)
    n_blocks = sum(len(p.blocks) for p in pages_parsed.values())
    n_tables = sum(len(p.tables) for p in pages_parsed.values())
    n_figures = sum(len(p.figures) for p in pages_parsed.values())

    print(f"[OK] LiteParse {('cached' if result.cached else 'fresh')} "
          f"in {result.elapsed_sec:.1f}s")
    print(f"     pages={n_pages}  blocks={n_blocks}  "
          f"tables={n_tables}  figures={n_figures}")
    print(f"     cache: {result.cache_dir}")

    # Write a small corpus index so downstream tools don't need to glob.
    index_path = os.path.join(
        args.output or config.output_dir(), config.INDEX_FILE_NAME,
    )
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump({
            "pdf_path":  result.pdf_path,
            "cache_dir": result.cache_dir,
            "cached":    result.cached,
            "elapsed_sec": result.elapsed_sec,
            "pages":     sorted(pages_parsed),
            "summary":   {
                "page_count":   n_pages,
                "block_count":  n_blocks,
                "table_count":  n_tables,
                "figure_count": n_figures,
            },
        }, f, ensure_ascii=False, indent=2)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="LiteParse subprocess wrapper CLI",
    )
    p.add_argument("--pdf", default=None, help="Path to source PDF.")
    p.add_argument("--output", default=None,
                   help=f"Output dir (default: {config.DEFAULT_OUTPUT_DIR}).")
    p.add_argument("--pages", default=None,
                   help="Comma-separated 1-based page filter.")
    p.add_argument("--check-binary", action="store_true",
                   help="Probe whether the lit binary is callable, then exit.")
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args()

    if args.check_binary:
        return cmd_check_binary()
    if not args.pdf:
        p.print_help()
        return 2
    return cmd_parse(args)


if __name__ == "__main__":
    raise SystemExit(main())
