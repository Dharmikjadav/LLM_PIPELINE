"""CLI for the KPI extractor.

Usage
─────
    python -m kpi_engine.run_extractor \
        --pages-dir output \
        --tables-dir table_engine/output \
        --output kpi_engine/output \
        --doc-id sun_pharma_ar_2024_25 \
        --verbose

Reads pdf_parser + table_engine output, writes:
    <output>/json/all_kpis.json
    <output>/json/by_page/p_<NNN>.json
    <output>/summary.json
"""

from __future__ import annotations

import argparse
import sys

from kpi_engine import config
from kpi_engine.engine import extract_kpis


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kpi_engine.run_extractor",
        description="Extract KPIs from pdf_parser + table_engine output.",
    )
    ap.add_argument("--pages-dir", default=config.DEFAULT_PAGES_DIR,
                    help=f"pdf_parser output dir (default: {config.DEFAULT_PAGES_DIR}).")
    ap.add_argument("--tables-dir", default=config.DEFAULT_TABLES_DIR,
                    help=f"table_engine output dir (default: {config.DEFAULT_TABLES_DIR}).")
    ap.add_argument("--output", default=config.DEFAULT_OUTPUT_DIR,
                    help=f"KPI engine output dir (default: {config.DEFAULT_OUTPUT_DIR}).")
    ap.add_argument("--tree", default=config.DEFAULT_TREE_PATH,
                    help="tree_index.json path for section-name lookup (optional).")
    ap.add_argument("--doc-id", default="doc",
                    help="Slug for this document, written into every KPI row.")
    ap.add_argument("--kpi-llm-review", action="store_true",
                    help="After heuristic extraction, send low-confidence "
                         "prose rows through a local Ollama model that "
                         "either confirms / corrects / rejects each. Adds "
                         "~3-5 min on a 290-page report (~40 LLM calls "
                         "with qwen2.5:3b on CPU).")
    ap.add_argument("--kpi-review-threshold", type=float, default=0.70,
                    help="Prose rows below this confidence are reviewed "
                         "(default: 0.70). Table rows are never reviewed.")
    ap.add_argument("--kpi-review-model", default="qwen2.5:3b",
                    help="Ollama model for the review pass (default: qwen2.5:3b).")
    ap.add_argument("--ollama-host", default="http://localhost:11434",
                    help="Ollama URL (default: http://localhost:11434).")
    ap.add_argument("--mongo-uri", default=None,
                    help="If set, ALSO upsert KPI rows into a typed "
                         "``kpis`` collection in MongoDB. Reads MONGO_URI "
                         "env var when omitted. JSON files remain "
                         "authoritative — Mongo accelerates cross-doc "
                         "queries (find_kpis(canonical=..., year=...)).")
    ap.add_argument("--mongo-db", default=None,
                    help="Mongo DB name (defaults to MONGO_DB env or 'pageindex').")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args(argv)

    summary = extract_kpis(
        pages_dir=args.pages_dir,
        tables_dir=args.tables_dir,
        output_dir=args.output,
        tree_path=args.tree,
        doc_id=args.doc_id,
        verbose=args.verbose,
        llm_review=args.kpi_llm_review,
        llm_review_threshold=args.kpi_review_threshold,
        llm_review_model=args.kpi_review_model,
        llm_review_host=args.ollama_host,
        mongo_uri=args.mongo_uri,
        mongo_db=args.mongo_db,
    )

    print(f"\nKPI extraction complete: {summary['total_rows']} row(s) "
          f"on {summary['pages_with_kpis']} page(s).")
    if summary.get("by_category"):
        cats = ", ".join(f"{k}={v}" for k, v in sorted(summary["by_category"].items()))
        print(f"By category: {cats}")
    if summary.get("by_source_type"):
        srcs = ", ".join(f"{k}={v}" for k, v in sorted(summary["by_source_type"].items()))
        print(f"By source:   {srcs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
