"""
TreeSearcher — the public API for Step 5: Tree Search Retrieval Engine.

Usage
─────
    from tree_search.searcher import TreeSearcher

    searcher = TreeSearcher(model="llama3.2")
    result = searcher.search(intent_dict, tree_path="tree_index/output/tree_index.json")
    print(result.to_dict())

Pipeline per query
──────────────────
1.  load_tree()           → list[SearchNode], total_pages
2.  detect_mode()         → "flat" | "deep"
3.  traverse()            → selected_nodes, search_path
4.  generate_reasoning()  → reasoning string
5.  compute_confidence()  → float
6.  Return SearchResult
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from tree_search.llm_reasoner import LLMReasoner
from tree_search.models.search_node import SearchNode
from tree_search.models.search_result import SearchResult
from tree_search.traverser import (
    build_search_path,
    compute_confidence,
    compute_page_range,
    traverse,
    _detect_mode,
)
from tree_search.utils.loader import flatten_tree, load_query_intent, load_tree

DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_HOST = "http://localhost:11434"
DEFAULT_TIMEOUT = 90   # was 45 — bumped so LLM reasoner completes on slow CPUs instead of falling back to rule-based scoring


class TreeSearcher:
    """Search a document tree for nodes relevant to a QueryIntent."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str = DEFAULT_HOST,
        timeout: int = DEFAULT_TIMEOUT,
        use_llm: bool = True,
    ) -> None:
        self.reasoner = LLMReasoner(
            model=model,
            host=host,
            timeout=timeout,
            enabled=use_llm,
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def search(
        self,
        intent: dict[str, Any],
        tree_path: str,
        output_path: str | None = None,
        verbose: bool = False,
    ) -> SearchResult:
        """Run tree search retrieval.

        Args:
            intent:      QueryIntent dict from Step 4 (or intent_from_query()).
            tree_path:   Path to tree_index.json (Step 3) or hierarchy.json (Step 2).
            output_path: Optional path to save the SearchResult JSON.
            verbose:     Print progress logs.

        Returns:
            SearchResult instance.
        """
        t0 = time.perf_counter()
        query = intent.get("original_query", intent.get("normalized_query", ""))
        self.reasoner.call_count = 0

        # ── 1. Load tree ───────────────────────────────────────────────────────
        if verbose:
            print(f"\n[TreeSearcher] Loading tree: {tree_path}")
        top_nodes, total_pages = load_tree(tree_path)
        all_flat = flatten_tree(top_nodes)
        mode = _detect_mode(top_nodes)

        if verbose:
            print(f"  {len(top_nodes)} top-level nodes | {len(all_flat)} total nodes | mode={mode}")

        if not top_nodes:
            return SearchResult.empty(query)

        # ── 2–3. Traverse ──────────────────────────────────────────────────────
        if verbose:
            print(f"  Traversing ({mode} mode)…")

        search_nodes = top_nodes if mode == "deep" else all_flat
        selected, raw_path = traverse(search_nodes, intent, self.reasoner, total_pages)

        if verbose:
            print(f"  Selected {len(selected)} node(s).")

        # ── 4. Generate reasoning ──────────────────────────────────────────────
        if verbose and selected:
            print(f"  Generating reasoning…")
        reasoning = self.reasoner.generate_reasoning(selected, intent, raw_path)

        # ── 5. Assemble result ────────────────────────────────────────────────
        path = build_search_path(selected) if selected else raw_path
        page_range = compute_page_range(selected)
        confidence = compute_confidence(selected, mode)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        result = SearchResult(
            query=query,
            search_path=path,
            selected_nodes=selected,
            reasoning=reasoning,
            confidence=confidence,
            page_range=page_range,
            search_stats={
                "mode":          mode,
                "total_nodes":   len(all_flat),
                "nodes_visited": len(search_nodes),
                "nodes_selected": len(selected),
                "llm_calls":     self.reasoner.call_count,
                "total_ms":      elapsed_ms,
            },
        )

        if verbose:
            print(
                f"\n[TreeSearcher] Done in {elapsed_ms}ms | "
                f"confidence={confidence:.3f} | "
                f"pages={page_range['start']}–{page_range['end']} | "
                f"LLM calls={self.reasoner.call_count}"
            )

        # ── 6. Save ───────────────────────────────────────────────────────────
        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as fh:
                json.dump(result.to_dict(), fh, ensure_ascii=False, indent=2)
            if verbose:
                print(f"  Result saved → {output_path}")

        return result

    def search_from_files(
        self,
        intent_path: str,
        tree_path: str,
        output_path: str | None = None,
        verbose: bool = False,
    ) -> SearchResult:
        """Convenience wrapper: load intent from JSON file then search."""
        intent = load_query_intent(intent_path)
        return self.search(intent, tree_path, output_path, verbose)
