"""CLI for the relationship engine — useful for testing in isolation
without re-running the full pipeline.

Example
───────
    python -m relationship_engine.run_builder \\
        --pages-dir output \\
        --tables-dir table_engine/output \\
        --images-dir vision_engine/output \\
        --kpi-dir kpi_engine/output \\
        --tree-path tree_index/output/tree_index.json \\
        --out output/relationships.json --verbose
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="relationship_engine.run_builder")
    ap.add_argument("--pages-dir",  default="output")
    ap.add_argument("--tables-dir", default="table_engine/output")
    ap.add_argument("--images-dir", default="vision_engine/output")
    ap.add_argument("--kpi-dir",    default="kpi_engine/output")
    ap.add_argument("--tree-path",  default="tree_index/output/tree_index.json")
    ap.add_argument("--out",        default="output/relationships.json")
    ap.add_argument("--doc-id",     default=None)
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args(argv)

    from relationship_engine.builder import build_relationships  # noqa: PLC0415
    out = build_relationships(
        pages_dir=args.pages_dir,
        tables_dir=args.tables_dir,
        images_dir=args.images_dir,
        kpi_dir=args.kpi_dir,
        tree_path=args.tree_path,
        out_path=args.out,
        doc_id=args.doc_id,
        verbose=args.verbose,
    )
    if not args.verbose:
        s = out.get("stats", {})
        print(f"wrote {s.get('total', 0)} edges across "
              f"{s.get('entities', 0)} entities → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
