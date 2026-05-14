"""
Pretty-print or interactively walk a built ``tree_index.json``.

(Named ``tree_inspect.py`` not ``inspect.py`` because the latter would shadow
Python's stdlib ``inspect`` module when run from this directory.)

Usage
─────
    python tree_inspect.py                              # print the whole tree
    python tree_inspect.py --depth 2                    # only show top 2 levels
    python tree_inspect.py --stats                      # just the summary stats
    python tree_inspect.py --grep "covid"               # filter nodes by title/summary
    python tree_inspect.py --node 0042                  # show one node + its children
    python tree_inspect.py --tree some/other/tree.json  # use a different tree file
    python tree_inspect.py --interactive                # walk the tree by node_id
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Force UTF-8 stdout so unicode arrows render on Windows cp1252 consoles.
try:  # pragma: no cover
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass


DEFAULT_TREE = "tree_index/output/tree_index.json"


# ── Pretty-printing helpers ──────────────────────────────────────────────────

class _C:
    BOLD = "\033[1m"
    DIM  = "\033[90m"
    CYAN = "\033[36m"
    YEL  = "\033[33m"
    END  = "\033[0m"


def _supports_color() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(text: str, color: str) -> str:
    if not _supports_color():
        return text
    return f"{color}{text}{_C.END}"


# ── Loading ──────────────────────────────────────────────────────────────────

def load_tree(path: str) -> dict[str, Any]:
    if not os.path.isfile(path):
        print(f"[ERROR] Tree file not found: {path}", file=sys.stderr)
        print("        Run `python run_pipeline.py --pdf_path your.pdf` first.",
              file=sys.stderr)
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── Stats ────────────────────────────────────────────────────────────────────

def collect_stats(tree: dict[str, Any]) -> dict[str, Any]:
    children = tree.get("children", [])

    counts = {"by_level": {}, "max_depth": 0, "total_nodes": 0,
              "with_summary": 0, "with_tables": 0, "with_images": 0,
              "page_coverage": set()}

    def walk(nodes: list[dict[str, Any]], depth: int = 1) -> None:
        counts["max_depth"] = max(counts["max_depth"], depth)
        for n in nodes:
            counts["total_nodes"] += 1
            lvl = n.get("level", "section")
            counts["by_level"][lvl] = counts["by_level"].get(lvl, 0) + 1
            if n.get("summary"):
                counts["with_summary"] += 1
            if n.get("tables"):
                counts["with_tables"] += 1
            if n.get("images"):
                counts["with_images"] += 1
            sp = n.get("start_page")
            ep = n.get("end_page")
            if isinstance(sp, int) and isinstance(ep, int):
                for p in range(sp, ep + 1):
                    counts["page_coverage"].add(p)
            walk(n.get("children", []), depth + 1)

    walk(children)
    counts["page_coverage_count"] = len(counts["page_coverage"])
    counts["page_coverage"] = None  # don't print the giant set
    return counts


def print_stats(tree: dict[str, Any]) -> None:
    s = collect_stats(tree)
    total_pages = tree.get("total_pages", 0)
    declared_count = tree.get("node_count", s["total_nodes"])
    builder = (tree.get("metadata") or {}).get("builder", "unknown")
    doc_name = (tree.get("metadata") or {}).get("doc_name", "")

    print(_c("Tree statistics", _C.BOLD))
    if doc_name:
        print(f"  Document     {doc_name}")
    print(f"  Builder      {builder}")
    print(f"  Total pages  {total_pages}")
    print(f"  Node count   {s['total_nodes']}  "
          f"({_c('declared:', _C.DIM)} {declared_count})")
    print(f"  Max depth    {s['max_depth']}")
    print(f"  Pages cover  {s['page_coverage_count']} / {total_pages} "
          f"({100 * s['page_coverage_count'] / max(total_pages, 1):.0f}%)")
    print(f"  With summary {s['with_summary']}")
    print(f"  With tables  {s['with_tables']}")
    print(f"  With images  {s['with_images']}")
    if s["by_level"]:
        print("  By level:")
        for lvl, n in sorted(s["by_level"].items(), key=lambda x: -x[1]):
            print(f"    {lvl:<14} {n}")


# ── Tree printing ────────────────────────────────────────────────────────────

def _format_node_line(node: dict[str, Any], indent: int) -> str:
    pad = "  " * indent
    title = node.get("title", "(no title)")
    nid = node.get("node_id", "?")
    sp = node.get("start_page", "?")
    ep = node.get("end_page", sp)
    page_str = f"p.{sp}" if sp == ep else f"p.{sp}-{ep}"
    extras = []
    if node.get("tables"):
        extras.append(f"{len(node['tables'])} tbl")
    if node.get("images"):
        extras.append(f"{len(node['images'])} img")
    extra_str = f"  [{', '.join(extras)}]" if extras else ""
    return f"{pad}{_c('['+nid+']', _C.DIM)} {_c(title, _C.BOLD)}  {_c(page_str, _C.CYAN)}{extra_str}"


def print_tree(tree: dict[str, Any], max_depth: int = 99,
               grep: str | None = None) -> None:
    children = tree.get("children", [])
    grep_l = grep.lower() if grep else None

    def walk(nodes: list[dict[str, Any]], depth: int = 0) -> int:
        printed = 0
        for n in nodes:
            if depth >= max_depth:
                continue
            if grep_l:
                hay = (n.get("title", "") + " " + n.get("summary", "")).lower()
                if grep_l not in hay:
                    # Still recurse (a child may match)
                    sub = walk(n.get("children", []), depth + 1)
                    printed += sub
                    continue
            print(_format_node_line(n, depth))
            summary = (n.get("summary") or "").strip()
            if summary and depth < max_depth - 1:
                snippet = summary.replace("\n", " ")[:140]
                print(f"{'  ' * (depth + 1)}{_c('└─', _C.DIM)} "
                      f"{_c(snippet, _C.YEL)}{'…' if len(summary) > 140 else ''}")
            printed += 1
            printed += walk(n.get("children", []), depth + 1)
        return printed

    printed = walk(children)
    if grep:
        print()
        print(_c(f"  {printed} node(s) matched grep '{grep}'", _C.DIM))


# ── Single-node lookup ───────────────────────────────────────────────────────

def find_node(tree: dict[str, Any], node_id: str) -> dict[str, Any] | None:
    target = node_id.zfill(4) if node_id.isdigit() else node_id

    def walk(nodes: list[dict[str, Any]]) -> dict[str, Any] | None:
        for n in nodes:
            if n.get("node_id") == target or n.get("node_id") == node_id:
                return n
            sub = walk(n.get("children", []))
            if sub:
                return sub
        return None

    return walk(tree.get("children", []))


def print_one_node(node: dict[str, Any]) -> None:
    print(_c(f"node_id      {node.get('node_id')}", _C.BOLD))
    print(f"title        {node.get('title')}")
    print(f"level        {node.get('level', 'section')}")
    print(f"pages        {node.get('start_page')} – {node.get('end_page')}")
    if node.get("tables"):
        print(f"tables       {len(node['tables'])}")
    if node.get("images"):
        print(f"images       {len(node['images'])}")
    summary = (node.get("summary") or "").strip()
    if summary:
        print()
        print(_c("summary", _C.BOLD))
        print(summary)
    children = node.get("children", [])
    if children:
        print()
        print(_c(f"children ({len(children)})", _C.BOLD))
        for c in children:
            print(_format_node_line(c, 1))


# ── Interactive walker ───────────────────────────────────────────────────────

def interactive(tree: dict[str, Any]) -> None:
    print(_c("Interactive tree browser", _C.BOLD))
    print("  Commands: <node_id> | top | stats | grep <term> | quit")
    print()
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line in ("q", "quit", "exit"):
            return
        if line == "top":
            print_tree(tree, max_depth=1)
            continue
        if line == "stats":
            print_stats(tree)
            continue
        if line.startswith("grep "):
            term = line[5:].strip()
            print_tree(tree, max_depth=2, grep=term)
            continue
        node = find_node(tree, line)
        if node:
            print_one_node(node)
        else:
            print(f"  no node with id {line!r}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="inspect",
        description="Inspect tree_index.json — print, filter, or browse.",
    )
    ap.add_argument("--tree", default=DEFAULT_TREE,
                    help=f"Path to tree_index.json (default: {DEFAULT_TREE})")
    ap.add_argument("--stats", action="store_true",
                    help="Just print summary statistics.")
    ap.add_argument("--depth", type=int, default=99,
                    help="Maximum depth to descend when printing.")
    ap.add_argument("--grep", default=None, metavar="TERM",
                    help="Only print nodes whose title or summary contains TERM.")
    ap.add_argument("--node", default=None, metavar="ID",
                    help="Show a single node by node_id (e.g. 0042 or '0042').")
    ap.add_argument("--interactive", "-i", action="store_true",
                    help="Open an interactive prompt to walk the tree.")
    args = ap.parse_args(argv)

    tree = load_tree(args.tree)

    if args.interactive:
        interactive(tree)
        return 0

    if args.node:
        node = find_node(tree, args.node)
        if not node:
            print(f"[ERROR] No node with id {args.node!r}", file=sys.stderr)
            return 1
        print_one_node(node)
        return 0

    print_stats(tree)
    if not args.stats:
        print()
        print(_c("Tree", _C.BOLD))
        print_tree(tree, max_depth=args.depth, grep=args.grep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
