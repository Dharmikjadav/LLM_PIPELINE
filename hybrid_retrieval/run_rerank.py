"""CLI for testing the hybrid reranker in isolation.

Loads a tree_index.json, runs tree search for the given query, then prints
the top-N selected_nodes with PageIndex score, semantic score, image score,
and blended score side-by-side. Useful for tuning ``SEMANTIC_WEIGHT``
against real corpora before flipping ``--hybrid`` on in production.

Example
───────
    python -m hybrid_retrieval.run_rerank \\
        --query "Revenue trend by region in FY23" \\
        --tree tree_index/output/tree_index.json \\
        --pages-dir output \\
        --tables-dir table_engine/output \\
        --images-dir vision_engine/output
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hybrid_retrieval.run_rerank")
    ap.add_argument("--query", required=True)
    ap.add_argument("--tree", default="tree_index/output/tree_index.json")
    ap.add_argument("--pages-dir", default="output")
    ap.add_argument("--tables-dir", default="table_engine/output")
    ap.add_argument("--images-dir", default="vision_engine/output")
    ap.add_argument("--pdf-path", default=None,
                    help="Optional. When supplied, the PDF size+mtime are "
                         "used as the cache key so re-indexing invalidates "
                         "the embedding cache automatically.")
    ap.add_argument("--doc-id", default="default",
                    help="Cache key for embeddings. Use the same id across "
                         "runs to reuse the cached vectors.")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--semantic-weight", type=float, default=None,
                    help="Defaults from hybrid_retrieval/config.py.")
    ap.add_argument("--model", default="qwen2.5:3b",
                    help="Tree-search routing model (intent + reasoning).")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args(argv)

    from hybrid_retrieval import HYBRID_AVAILABLE, MISSING_DEPS  # noqa: PLC0415
    if not HYBRID_AVAILABLE:
        print(f"hybrid retrieval deps missing: {MISSING_DEPS}", file=sys.stderr)
        print("install: pip install -r hybrid_retrieval/requirements.txt",
              file=sys.stderr)
        return 1

    # Lazy imports so missing deps print the clean message above.
    from hybrid_retrieval.reranker import HybridReranker  # noqa: PLC0415
    from query_engine import QueryEngine  # noqa: PLC0415
    from tree_search import TreeSearcher  # noqa: PLC0415
    from hybrid_retrieval import config  # noqa: PLC0415

    intent = QueryEngine(model=args.model, use_llm=False).analyze(args.query)
    intent_dict = intent.to_dict() if hasattr(intent, "to_dict") else intent
    raw = TreeSearcher(model=args.model).search(intent, args.tree)
    sr = raw.to_dict() if hasattr(raw, "to_dict") else raw
    before = [
        {
            "node_id":  n.get("node_id"),
            "title":    n.get("title"),
            "score":    round(float(n.get("score", 0.0)), 4),
            "pages":    f"{n.get('start_page')}-{n.get('end_page')}",
        }
        for n in (sr.get("selected_nodes") or [])[: args.top_k]
    ]

    sw = args.semantic_weight if args.semantic_weight is not None else config.SEMANTIC_WEIGHT
    reranker = HybridReranker(semantic_weight=sw, rerank_top_k=args.top_k)
    sr = reranker.rerank(
        sr, intent_dict,
        doc_id=args.doc_id,
        pages_dir=args.pages_dir,
        tables_dir=args.tables_dir,
        images_dir=args.images_dir,
        pdf_path=args.pdf_path,
        verbose=args.verbose,
    )
    after = [
        {
            "node_id":  n.get("node_id"),
            "title":    n.get("title"),
            "page_idx": round(float(n.get("_pageindex_score", 0.0)), 4),
            "semantic": round(float(n.get("_semantic_score", 0.0)), 4),
            "image":    round(float(n.get("_image_score", 0.0)), 4),
            "blended":  round(float(n.get("_blended_score", 0.0)), 4),
            "pages":    f"{n.get('start_page')}-{n.get('end_page')}",
        }
        for n in (sr.get("selected_nodes") or [])[: args.top_k]
    ]

    print("\n=== BEFORE rerank (PageIndex only) ===")
    print(json.dumps(before, indent=2, ensure_ascii=False))
    print("\n=== AFTER rerank (hybrid) ===")
    print(json.dumps(after, indent=2, ensure_ascii=False))
    print("\n=== stats ===")
    print(json.dumps(sr.get("search_stats", {}), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
