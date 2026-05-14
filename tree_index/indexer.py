"""
TreeIndexer — the main orchestrator for Step 3.

Pipeline
────────
1.  Load Step-2 hierarchy.json.
2.  Load Step-1 page texts (for richer summaries). Optional.
3.  Assign structured node IDs  (001, 001.002, 001.002.003, …).
4.  Compute start_page / end_page for every node.
5.  Walk the tree recursively, building IndexNode objects:
      a. Generate summary via Ollama (or fallback snippet).
      b. Copy tables and images from the hierarchy node.
6.  Save tree_index.json (the target PageIndex format).
7.  Save outline.txt (human-readable).
8.  Return the list of top-level IndexNodes.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from tree_index.models.index_node import IndexNode
from tree_index.page_ranger import assign_node_ids, assign_page_ranges
from tree_index.summarizer import Summarizer
from tree_index.utils.loader import load_hierarchy, load_page_texts


# Concurrency for per-node summarization. Bumped from 3→5 for the 16 GB
# RTX-class GPU target — Ollama serializes the actual GPU compute, but 5
# in-flight requests overlap prompt-prep, JSON parsing, and HTTP I/O with
# the previous call's GPU pass. With keep_alive=30m (lib/ollama_client.py)
# the model stays resident, so the 5th worker pays no model-reload tax.
# Drop back to 3 on 8 GB GPUs or pure CPU.
SUMMARIZE_WORKERS = 5


class TreeIndexer:
    """Build the PageIndex-style tree index from a Step-2 hierarchy."""

    def __init__(
        self,
        ollama_model: str = "qwen2.5:3b",
        ollama_host: str = "http://localhost:11434",
        ollama_timeout: int = 60,
        summarize: bool = True,
    ) -> None:
        self._ollama_model = ollama_model
        self.summarizer = Summarizer(
            model=ollama_model,
            host=ollama_host,
            timeout=ollama_timeout,
            enabled=summarize,
        )

    # ── TOC-first builder (uses pageindex_core, ported from VectifyAI) ────────

    def build_from_pdf(
        self,
        pdf_path: str,
        output_dir: str = "tree_index/output",
        include_node_text: bool = False,
        include_node_summary: bool = True,
        toc_check_page_num: int | None = None,
        max_page_num_each_node: int | None = None,
        max_token_num_each_node: int | None = None,
        verbose: bool = False,
    ) -> dict:
        """Build tree_index.json directly from a PDF using the TOC-first
        algorithm ported from VectifyAI/PageIndex.

        Args:
            pdf_path:                Path to the source PDF.
            output_dir:              Where to write tree_index.json.
            include_node_text:       Store each node's text in the tree JSON.
            include_node_summary:    Per-node LLM summary (very expensive —
                                     adds one LLM call per node).
            toc_check_page_num:      Max pages scanned for the TOC (default 20).
                                     Lower = fewer LLM calls for TOC detection.
            max_page_num_each_node:  Subdivide nodes larger than this (default 10).
            max_token_num_each_node: Subdivide nodes longer than this (default 20000).
            verbose:                 Print progress.

        Raises ImportError if pageindex_core is not installed, so callers can
        catch and fall back to the heading-based ``build()``.
        """
        # Deferred import: pageindex_core brings litellm + pyyaml; keep this
        # method opt-in so the legacy path still works without those deps.
        from pageindex_core import page_index, to_tree_index_format, write_tree_index_json  # noqa: PLC0415
        from pageindex_core.utils import get_number_of_pages  # noqa: PLC0415

        if verbose:
            print(f"\n[TreeIndexer] Building TOC-first tree with pageindex_core "
                  f"(model=ollama/{self._ollama_model}, "
                  f"summary={'on' if include_node_summary else 'off'}, "
                  f"toc_check_pages={toc_check_page_num or 'default(20)'}) ...")

        t0 = time.perf_counter()

        # Only pass overrides that are explicitly set — pageindex_core uses
        # config.yaml defaults when a kwarg is None.
        kwargs: dict = {
            "model":                    self._ollama_model,
            "if_add_node_id":           "yes",
            "if_add_node_summary":      "yes" if include_node_summary else "no",
            "if_add_node_text":         "yes" if include_node_text else "no",
            "if_add_doc_description":   "no",
        }
        if toc_check_page_num is not None:
            kwargs["toc_check_page_num"] = toc_check_page_num
        if max_page_num_each_node is not None:
            kwargs["max_page_num_each_node"] = max_page_num_each_node
        if max_token_num_each_node is not None:
            kwargs["max_token_num_each_node"] = max_token_num_each_node

        result = page_index(pdf_path, **kwargs)

        if not (result or {}).get("structure"):
            raise RuntimeError(
                "pageindex_core returned an empty structure — TOC-first builder "
                "could not produce any nodes for this PDF. Caller should fall "
                "back to the heading-based path."
            )

        total_pages = get_number_of_pages(pdf_path)
        payload     = to_tree_index_format(result, total_pages=total_pages)
        out_path    = write_tree_index_json(payload, output_dir=output_dir)

        if verbose:
            elapsed = time.perf_counter() - t0
            print(f"[TreeIndexer] TOC-first tree built in {elapsed:.1f}s — "
                  f"{payload['node_count']} nodes → {out_path}")
        return payload

    def build(
        self,
        hierarchy_path: str,
        pages_path: str | None = None,
        output_dir: str = "tree_index/output",
        verbose: bool = False,
    ) -> list[IndexNode]:
        """Run the full tree indexing pipeline.

        Args:
            hierarchy_path: Path to hierarchy.json from Step 2.
            pages_path:     Path to all_pages.json or page JSON directory
                            from Step 1 (optional — enriches summaries).
            output_dir:     Where to write tree_index.json and outline.txt.
            verbose:        Print progress.

        Returns:
            List of top-level IndexNode objects.
        """
        os.makedirs(output_dir, exist_ok=True)
        t0 = time.perf_counter()

        # ── 1. Load hierarchy ──────────────────────────────────────────────────
        if verbose:
            print(f"\n[TreeIndexer] Loading hierarchy: {hierarchy_path}")
        hierarchy = load_hierarchy(hierarchy_path)
        total_pages: int = hierarchy.get("total_pages", 1)
        raw_children: list[dict] = hierarchy.get("children", [])

        if not raw_children:
            warnings.warn("Hierarchy has no children — empty tree index.")
            _save(
                [], total_pages, output_dir,
                metadata={
                    "builder":      "headings",
                    "hierarchy_path": hierarchy_path,
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                    "empty":        True,
                },
            )
            return []

        if verbose:
            print(f"  total_pages={total_pages}, top-level nodes={len(raw_children)}")

        # ── 2. Load page texts (optional) ─────────────────────────────────────
        page_texts: dict[int, str] = {}
        if pages_path:
            if verbose:
                print(f"  Loading page texts from: {pages_path}")
            page_texts = load_page_texts(pages_path)

        # ── 3. Assign structured node IDs ─────────────────────────────────────
        assign_node_ids(raw_children)

        # ── 4. Assign start_page / end_page ───────────────────────────────────
        assign_page_ranges(raw_children, parent_end_page=total_pages)

        # ── 5. Build IndexNode tree with progress bar ─────────────────────────
        all_raw = _flatten(raw_children)
        if verbose:
            print(f"  Building index for {len(all_raw)} total nodes…")

        progress = tqdm(
            total=len(all_raw),
            desc="Indexing",
            unit="node",
            ncols=80,
            disable=not verbose,
        )

        # Pre-compute every node's summary in parallel. Was sequential
        # in a depth-first ``for node in nodes: summarize(node)`` walk;
        # on a 290-page report with 50+ nodes that meant 50 serial 2-8 s
        # LLM calls dominating runtime. Each worker mutates raw["_summary"]
        # in place, so the subsequent _build_nodes walk is purely a
        # tree-shape reconstruction with O(1) summary lookups.
        self._precompute_summaries(all_raw, page_texts, progress)

        top_nodes = self._build_nodes(raw_children, page_texts, progress=None)
        progress.close()

        # ── 6. Save ───────────────────────────────────────────────────────────
        elapsed = time.perf_counter() - t0
        # Audit trail — mirrors the ``builder: "pageindex_core"`` stamp written
        # by ``pageindex_core/adapter.py::to_tree_index_format``. Ops can now
        # diff ``tree_index.json`` and know which builder produced the file
        # (TOC-first vs. heading-based) without re-reading the pipeline log.
        index_path, outline_path = _save(
            top_nodes, total_pages, output_dir,
            metadata={
                "builder":         "headings",
                "hierarchy_path":  hierarchy_path,
                "summarize":       self.summarizer.enabled,
                "ollama_model":    self._ollama_model,
                "elapsed_sec":     round(elapsed, 3),
            },
        )
        if verbose:
            print(
                f"\n[TreeIndexer] Done in {elapsed:.2f}s\n"
                f"  tree_index.json → {index_path}\n"
                f"  outline.txt     → {outline_path}"
            )

        return top_nodes

    # ── Private ────────────────────────────────────────────────────────────────

    def _precompute_summaries(
        self,
        all_raw: list[dict],
        page_texts: dict[int, str],
        progress: tqdm,
    ) -> None:
        """Fill ``raw["_summary"]`` for every flattened node, in parallel.

        Worker count is bounded by ``SUMMARIZE_WORKERS`` (3). The
        Summarizer wraps lib.ollama_client.OllamaClient which is
        thread-safe per-request (no shared mutable state inside the
        request path). Failures are caught per-node so one bad LLM call
        cannot abort the whole indexing run.
        """

        def _one(raw: dict) -> dict:
            try:
                title = raw.get("text", "").strip() or raw.get("title", "Untitled")
                snippet = raw.get("text_snippet", "")
                start_page = raw.get("start_page", raw.get("page_number", 1))
                end_page = raw.get("end_page", start_page)
                raw["_summary"] = self.summarizer.summarize(
                    title=title,
                    text_snippet=snippet,
                    page_texts=page_texts,
                    start_page=start_page,
                    end_page=end_page,
                )
            except Exception as exc:
                warnings.warn(f"[tree_index] summary failed for "
                              f"{raw.get('node_id', '?')}: {exc}")
                raw["_summary"] = (raw.get("text_snippet", "") or "").strip()[:250]
            return raw

        with ThreadPoolExecutor(max_workers=SUMMARIZE_WORKERS) as pool:
            for _ in pool.map(_one, all_raw):
                progress.update(1)

    def _build_nodes(
        self,
        raw_nodes: list[dict],
        page_texts: dict[int, str],
        progress: tqdm | None,
    ) -> list[IndexNode]:
        result: list[IndexNode] = []
        for raw in raw_nodes:
            node = self._build_one(raw, page_texts, progress)
            result.append(node)
        return result

    def _build_one(
        self,
        raw: dict,
        page_texts: dict[int, str],
        progress: tqdm | None,
    ) -> IndexNode:
        title = raw.get("text", "").strip() or raw.get("title", "Untitled")
        start_page = raw.get("start_page", raw.get("page_number", 1))
        end_page = raw.get("end_page", start_page)
        snippet = raw.get("text_snippet", "")
        level = raw.get("level", "section")

        # Summary was computed up-front in _precompute_summaries; fall back
        # to a synchronous call only if pre-compute was skipped (e.g. the
        # caller built nodes directly without going through ``build()``).
        if "_summary" in raw:
            summary = raw["_summary"]
        else:
            summary = self.summarizer.summarize(
                title=title,
                text_snippet=snippet,
                page_texts=page_texts,
                start_page=start_page,
                end_page=end_page,
            )

        children = self._build_nodes(raw.get("children", []), page_texts, progress)

        if progress is not None:
            progress.update(1)

        return IndexNode(
            node_id=raw["node_id"],
            title=title,
            level=level,
            start_page=start_page,
            end_page=end_page,
            summary=summary,
            children=children,
            tables=raw.get("tables", []),
            images=raw.get("images", []),
            metadata={
                "font_size": raw.get("font_size", 0.0),
                "is_bold": raw.get("is_bold", False),
                "bbox": raw.get("bbox", []),
                "original_level": raw.get("metadata", {}).get("original_level"),
            },
        )


# ── File helpers ───────────────────────────────────────────────────────────────

def _save(
    top_nodes: list[IndexNode],
    total_pages: int,
    output_dir: str,
    metadata: dict | None = None,
) -> tuple[str, str]:
    index_path = os.path.join(output_dir, "tree_index.json")
    outline_path = os.path.join(output_dir, "outline.txt")

    payload = {
        "total_pages": total_pages,
        "node_count": _count(top_nodes),
        "children": [n.to_dict() for n in top_nodes],
        "metadata": metadata or {"builder": "headings"},
    }
    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    outline_lines = [n.to_outline(indent=0) for n in top_nodes]
    with open(outline_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(outline_lines))

    return index_path, outline_path


def _flatten(nodes: list[dict]) -> list[dict]:
    """Flatten the tree into a list (for counting)."""
    out: list[dict] = []
    for n in nodes:
        out.append(n)
        out.extend(_flatten(n.get("children", [])))
    return out


def _count(nodes: list[IndexNode]) -> int:
    total = len(nodes)
    for n in nodes:
        total += _count(n.children)
    return total
