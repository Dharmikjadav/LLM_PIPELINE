"""
CLI for block_index: build, query, chunk.

Build the index from existing pipeline outputs::

    python -m block_index.run_indexer build ^
        --pages-dir   output ^
        --tables-dir  table_engine/output ^
        --vision-dir  vision_engine/output ^
        --regions-dir output/regions ^
        --tree-path   tree_index/output/tree_index.json ^
        --doc-id      mydoc ^
        --output      block_index/output ^
        --verbose

Query the index (any subset of filters; results are printed as JSON)::

    python -m block_index.run_indexer query ^
        --output block_index/output ^
        --types table ^
        --pages 22,23 ^
        --query "asia revenue" ^
        --top-k 5

Run the layout-aware chunker over a built index::

    python -m block_index.run_indexer chunk ^
        --output block_index/output ^
        --max-tokens 800
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from block_index import (
    BlockIndexBuilder,
    BlockRetriever,
    BlockStore,
    DoclingChunker,
    LayoutAwareChunker,
)
from block_index import config


def cmd_build(args: argparse.Namespace) -> int:
    builder = BlockIndexBuilder(
        pages_dir   = args.pages_dir,
        tables_dir  = args.tables_dir,
        vision_dir  = args.vision_dir,
        regions_dir = args.regions_dir,
        tree_path   = args.tree_path,
        doc_id      = args.doc_id,
        output_dir  = args.output,
        verbose     = args.verbose,
    )
    blocks = builder.build()
    print(f"block_index: built {len(blocks)} block(s) -> {args.output}/")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    store = BlockStore.load(args.output, doc_id=args.doc_id)
    if len(store) == 0:
        print(f"block_index: no blocks found in {args.output}/", file=sys.stderr)
        return 1
    retriever = BlockRetriever(store)

    types   = _split_comma(args.types)
    pages   = [int(p) for p in _split_comma(args.pages)] if args.pages else None
    labels  = _split_comma(args.semantic_labels)
    sections = _split_comma(args.sections)
    if args.query:
        hits = retriever.search(
            args.query,
            top_k=args.top_k,
            types=types or None,
            pages=pages,
            semantic_labels=labels or None,
            sections=sections or None,
            min_confidence=args.min_confidence,
        )
        out = [h.to_dict() for h in hits]
    else:
        blocks = retriever.filter(
            types=types or None,
            pages=pages,
            section_ids=sections or None,
            semantic_labels=labels or None,
            min_confidence=args.min_confidence,
            exclude_headers_footers=args.exclude_running,
        )
        out = [b.to_dict() for b in blocks[: args.top_k]]
    print(json.dumps({"count": len(out), "results": out},
                     ensure_ascii=False, indent=2))
    return 0


def cmd_chunk(args: argparse.Namespace) -> int:
    store = BlockStore.load(args.output, doc_id=args.doc_id)
    if len(store) == 0:
        print(f"block_index: no blocks found in {args.output}/", file=sys.stderr)
        return 1
    if args.docling:
        chunker = DoclingChunker(doc_id=store.doc_id,
                                   max_tokens=args.max_tokens)
    else:
        chunker = LayoutAwareChunker(max_tokens=args.max_tokens)
    chunks = chunker.chunk_store(store) if not args.docling \
             else chunker.chunk_blocks(store.blocks(), doc_id=store.doc_id)

    out_path = os.path.join(args.output, config.CHUNKS_JSON_NAME)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "doc_id":      store.doc_id,
            "chunk_count": len(chunks),
            "chunks":      [c.to_dict() for c in chunks],
        }, f, ensure_ascii=False, indent=config.INDENT_JSON)
    print(f"block_index: {len(chunks)} chunk(s) -> {out_path}")
    return 0


def _split_comma(value: str | None) -> list[str]:
    if not value:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


def main() -> int:
    p = argparse.ArgumentParser(description="block_index CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Build the block index.")
    pb.add_argument("--pages-dir",   default="output")
    pb.add_argument("--tables-dir",  default="table_engine/output")
    pb.add_argument("--vision-dir",  default="vision_engine/output")
    pb.add_argument("--regions-dir", default="output/regions")
    pb.add_argument("--tree-path",   default="tree_index/output/tree_index.json")
    pb.add_argument("--doc-id",      default=None)
    pb.add_argument("--output",      default=config.DEFAULT_OUTPUT_DIR)
    pb.add_argument("--verbose", action="store_true")
    pb.set_defaults(func=cmd_build)

    pq = sub.add_parser("query", help="Filter / search the block index.")
    pq.add_argument("--output", default=config.DEFAULT_OUTPUT_DIR)
    pq.add_argument("--doc-id", default=None)
    pq.add_argument("--types", help="Comma-separated block_type filter "
                                     "(e.g. table,chart,heading).")
    pq.add_argument("--pages", help="Comma-separated 1-based page list.")
    pq.add_argument("--sections", help="Comma-separated section_id list.")
    pq.add_argument("--semantic-labels", help="Comma-separated label list.")
    pq.add_argument("--query", help="Keyword query.")
    pq.add_argument("--top-k", type=int, default=10)
    pq.add_argument("--min-confidence", type=float, default=0.0)
    pq.add_argument("--exclude-running", action="store_true",
                    help="Exclude HEADER/FOOTER blocks.")
    pq.set_defaults(func=cmd_query)

    pc = sub.add_parser("chunk", help="Run layout-aware chunking.")
    pc.add_argument("--output", default=config.DEFAULT_OUTPUT_DIR)
    pc.add_argument("--doc-id", default=None)
    pc.add_argument("--max-tokens", type=int,
                    default=config.MAX_TOKENS_PER_CHUNK)
    pc.add_argument("--docling", action="store_true",
                    help="Use Docling HybridChunker fallback path "
                         "(requires `pip install docling`).")
    pc.set_defaults(func=cmd_chunk)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
