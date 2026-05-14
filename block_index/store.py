"""
In-memory store for the block index.

The store holds every ``Block`` in RAM and maintains the secondary
indices the retriever needs for O(1) filter dispatch:

  - ``by_id``:           block_id   → Block
  - ``by_page``:         page_num   → list[Block]
  - ``by_section``:      section_id → list[Block]
  - ``by_type``:         block_type → list[Block]
  - ``by_semantic_lbl``: label      → list[Block]
  - ``headings``:        lower(heading_text) → list[Block]

Construction is from a single ``blocks.json`` written by the builder.
The store does NOT re-derive indices from disk per query — they live
in memory and are stable for the lifetime of the store object.

Doc isolation
─────────────
One store per document. For multi-doc corpus operation, the retriever
holds a dict ``{doc_id → BlockStore}`` and dispatches per-doc.
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Iterator

from block_index import config
from block_index.models import Block


class BlockStore:
    """In-memory block index + multi-key lookup."""

    def __init__(self, doc_id: str | None = None) -> None:
        self.doc_id: str | None = doc_id
        self._by_id:           dict[str, Block]       = {}
        self._by_page:         dict[int, list[Block]] = {}
        self._by_section:      dict[str, list[Block]] = {}
        self._by_type:         dict[str, list[Block]] = {}
        self._by_semantic_lbl: dict[str, list[Block]] = {}
        self._headings:        dict[str, list[Block]] = {}
        # Pre-computed lower-cased text for fast keyword scoring.
        self._lower_text:      dict[str, str]         = {}

    # ── Construction ─────────────────────────────────────────────────────────

    @classmethod
    def load(cls, output_dir: str, doc_id: str | None = None) -> "BlockStore":
        """Load from a builder-produced ``output_dir/blocks.json``.

        Returns an empty store (no warning) if the file is missing — the
        caller can then build before retrying.
        """
        store = cls(doc_id=doc_id)
        blocks_path = os.path.join(output_dir, config.BLOCKS_JSON_NAME)
        if not os.path.isfile(blocks_path):
            return store
        try:
            with open(blocks_path, encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            warnings.warn(f"[block_index] load {blocks_path}: {exc}")
            return store
        store.doc_id = doc_id or payload.get("doc_id")
        for d in payload.get("blocks", []) or []:
            store.add(Block.from_dict(d))
        return store

    @classmethod
    def from_blocks(
        cls, blocks: list[Block], doc_id: str | None = None,
    ) -> "BlockStore":
        store = cls(doc_id=doc_id)
        for b in blocks:
            store.add(b)
        return store

    # ── Mutation ─────────────────────────────────────────────────────────────

    def add(self, block: Block) -> None:
        self._by_id[block.block_id] = block
        self._by_page.setdefault(block.page, []).append(block)
        self._by_type.setdefault(block.block_type, []).append(block)
        if block.section_id:
            self._by_section.setdefault(block.section_id, []).append(block)
        for lbl in block.semantic_labels:
            self._by_semantic_lbl.setdefault(lbl, []).append(block)
        if block.heading_text:
            self._headings.setdefault(
                block.heading_text.lower(), []
            ).append(block)
        # Lower-case ``text`` once for keyword scoring later.
        self._lower_text[block.block_id] = (block.text or "").lower()

    # ── Accessors ────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._by_id)

    def __iter__(self) -> Iterator[Block]:
        return iter(self._by_id.values())

    def get(self, block_id: str) -> Block | None:
        return self._by_id.get(block_id)

    def lower_text(self, block_id: str) -> str:
        return self._lower_text.get(block_id, "")

    def blocks(self) -> list[Block]:
        return list(self._by_id.values())

    def page_count(self) -> int:
        return len(self._by_page)

    def pages(self) -> list[int]:
        return sorted(self._by_page)

    # ── Index getters (used by the retriever) ────────────────────────────────

    def by_page(self, page: int) -> list[Block]:
        return list(self._by_page.get(page, []))

    def by_pages(self, pages: list[int]) -> list[Block]:
        out: list[Block] = []
        for p in pages:
            out.extend(self._by_page.get(p, []))
        return out

    def by_section(self, section_id: str) -> list[Block]:
        return list(self._by_section.get(section_id, []))

    def by_type(self, block_type: str) -> list[Block]:
        return list(self._by_type.get(block_type, []))

    def by_types(self, block_types: list[str]) -> list[Block]:
        out: list[Block] = []
        for t in block_types:
            out.extend(self._by_type.get(t, []))
        return out

    def by_semantic_label(self, label: str) -> list[Block]:
        return list(self._by_semantic_lbl.get(label.lower(), []))

    def headings_containing(self, query: str) -> list[Block]:
        """Return every HEADING whose text contains ``query`` (case-insensitive)."""
        q = (query or "").strip().lower()
        if not q:
            return []
        out: list[Block] = []
        for txt, blocks in self._headings.items():
            if q in txt:
                out.extend(blocks)
        return out

    def section_ids(self) -> list[str]:
        return sorted(self._by_section)

    # ── Persistence helpers ──────────────────────────────────────────────────

    def save(self, output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, config.BLOCKS_JSON_NAME)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "doc_id":      self.doc_id,
                "block_count": len(self),
                "blocks":      [b.to_dict() for b in self.blocks()],
            }, f, ensure_ascii=False, indent=config.INDENT_JSON)


__all__ = ["BlockStore"]
