"""
HierarchyDetector — the main orchestrator for Step 2.

Pipeline
────────
1.  Load page JSON produced by Step 1 (pdf_parser).
2.  Flatten all headings across pages into a single ordered list.
3.  Phase A — LLM style mapping (one Ollama call):
      OllamaAnalyzer.build_style_mapping() sends a sample of unique heading
      styles and gets back a (font_size, is_bold) → semantic level mapping.
4.  Phase B — Title detection (one Ollama call):
      OllamaAnalyzer.detect_title() identifies the document title text.
5.  Apply the style mapping to all headings → classified heading list.
6.  Build the tree with tree_builder.build_tree().
7.  Save:
      output/hierarchy.json   — full tree as JSON
      output/outline.txt      — human-readable indented outline
8.  Return the root HierarchyNode.
"""

from __future__ import annotations

import json
import os
import time
import warnings

from hierarchy_detector.llm_analyzer import (
    OllamaAnalyzer,
    apply_style_mapping,
)
from hierarchy_detector.models.node import HierarchyNode
from hierarchy_detector.tree_builder import build_tree, tree_to_dict, tree_to_outline
from hierarchy_detector.utils.loader import extract_all_headings, load_pages


class HierarchyDetector:
    """Detect and build the document hierarchy from Step-1 parser output."""

    def __init__(
        self,
        ollama_model: str = "qwen2.5:3b",
        ollama_host: str = "http://localhost:11434",
        ollama_timeout: int = 120,
    ) -> None:
        self.analyzer = OllamaAnalyzer(
            model=ollama_model,
            host=ollama_host,
            timeout=ollama_timeout,
        )

    def detect(
        self,
        input_path: str,
        output_dir: str = "hierarchy_detector/output",
        verbose: bool = False,
    ) -> HierarchyNode:
        """Run the full hierarchy detection pipeline.

        Args:
            input_path:  Path to all_pages.json or a directory of page JSONs.
            output_dir:  Where to save hierarchy.json and outline.txt.
            verbose:     Print progress steps.

        Returns:
            The virtual ROOT HierarchyNode (its children are the tree).
        """
        os.makedirs(output_dir, exist_ok=True)
        t0 = time.perf_counter()

        # ── 1. Load ────────────────────────────────────────────────────────────
        if verbose:
            print(f"\n[HierarchyDetector] Loading pages from: {input_path}")
        pages = load_pages(input_path)
        if verbose:
            print(f"  Loaded {len(pages)} pages.")

        # ── 2. Extract headings ────────────────────────────────────────────────
        all_headings = extract_all_headings(pages)
        if verbose:
            print(f"  Found {len(all_headings)} headings across all pages.")

        if not all_headings:
            warnings.warn("No headings found in the document. Returning empty tree.")
            from hierarchy_detector.models.node import HierarchyNode as _N
            empty_root = _N.make("root", "__ROOT__", 0, metadata={"total_pages": len(pages)})
            hierarchy_path = os.path.join(output_dir, "hierarchy.json")
            outline_path = os.path.join(output_dir, "outline.txt")
            with open(hierarchy_path, "w", encoding="utf-8") as fh:
                json.dump(tree_to_dict(empty_root), fh, ensure_ascii=False, indent=2)
            with open(outline_path, "w", encoding="utf-8") as fh:
                fh.write(tree_to_outline(empty_root))
            if verbose:
                print(
                    f"  hierarchy.json → {hierarchy_path} (empty)\n"
                    f"  outline.txt    → {outline_path} (empty)"
                )
            return empty_root

        # ── 3. LLM Phase A — style mapping ────────────────────────────────────
        if verbose:
            print(f"  [LLM] Building style mapping via Ollama ({self.analyzer.model})…")
        style_mapping = self.analyzer.build_style_mapping(all_headings)
        if verbose:
            print(f"  Style mapping: {style_mapping}")

        # ── 4. LLM Phase B — title detection ──────────────────────────────────
        if verbose:
            print("  [LLM] Detecting document title…")
        title_text = self.analyzer.detect_title(all_headings)
        if verbose:
            print(f"  Title detected: {title_text!r}")

        # ── 5. Classify all headings ───────────────────────────────────────────
        classified = apply_style_mapping(all_headings, style_mapping, title_text)
        if verbose:
            level_counts = {}
            for h in classified:
                lv = h["hierarchy_level"]
                level_counts[lv] = level_counts.get(lv, 0) + 1
            print(f"  Classification summary: {level_counts}")

        # ── 6. Build tree ──────────────────────────────────────────────────────
        if verbose:
            print("  Building hierarchy tree…")
        root = build_tree(classified, pages)

        # ── 7. Save outputs ────────────────────────────────────────────────────
        hierarchy_path = os.path.join(output_dir, "hierarchy.json")
        outline_path = os.path.join(output_dir, "outline.txt")

        with open(hierarchy_path, "w", encoding="utf-8") as fh:
            json.dump(tree_to_dict(root), fh, ensure_ascii=False, indent=2)

        with open(outline_path, "w", encoding="utf-8") as fh:
            fh.write(tree_to_outline(root))

        elapsed = time.perf_counter() - t0
        if verbose:
            print(
                f"\n[HierarchyDetector] Done in {elapsed:.2f}s\n"
                f"  hierarchy.json → {hierarchy_path}\n"
                f"  outline.txt    → {outline_path}"
            )

        return root
