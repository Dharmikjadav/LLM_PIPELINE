"""
Layout-aware, section-aware, table-preserving chunking.

The chunker NEVER:
  - splits a block in half (a paragraph is atomic),
  - splits a table (a TABLE block is its own chunk minimum),
  - crosses a section boundary when ``respect_sections=True``,
  - chunks by raw character count.

The chunker MAY:
  - emit a chunk larger than ``max_tokens`` when a single block is
    itself larger (typically a wide / tall table),
  - merge adjacent small chunks within the same section when the
    sum stays under ``max_tokens``,
  - open a new chunk at every HEADING block when ``break_at_headings``.

Two public entry points:

  - ``LayoutAwareChunker.chunk_blocks(blocks)``  arbitrary block list
  - ``LayoutAwareChunker.chunk_store(store)``    convenience over BlockStore

Both return ``list[Chunk]``. Chunks are written to JSON by the
caller; the chunker itself is stateless.
"""

from __future__ import annotations

import math
from typing import Iterable

from block_index import config
from block_index.models import Block, BlockType, Chunk
from block_index.store import BlockStore


class LayoutAwareChunker:
    """Coordinate-driven, structure-preserving chunker."""

    def __init__(
        self,
        max_tokens: int = config.MAX_TOKENS_PER_CHUNK,
        min_tokens: int = config.MIN_TOKENS_PER_CHUNK,
        respect_sections: bool = config.RESPECT_SECTIONS,
        break_at_headings: bool = config.BREAK_AT_HEADINGS,
        preserve_tables: bool = config.PRESERVE_TABLES,
        preserve_charts: bool = config.PRESERVE_CHARTS,
        include_heading_in_chunk: bool = config.INCLUDE_HEADING_IN_CHUNK,
    ) -> None:
        self.max_tokens               = max_tokens
        self.min_tokens               = min_tokens
        self.respect_sections         = respect_sections
        self.break_at_headings        = break_at_headings
        self.preserve_tables          = preserve_tables
        self.preserve_charts          = preserve_charts
        self.include_heading_in_chunk = include_heading_in_chunk

    # ── Public API ───────────────────────────────────────────────────────────

    def chunk_store(self, store: BlockStore) -> list[Chunk]:
        return self.chunk_blocks(store.blocks(), doc_id=store.doc_id)

    def chunk_blocks(
        self, blocks: Iterable[Block], doc_id: str | None = None,
    ) -> list[Chunk]:
        # Stable document order: page then reading_order.
        sorted_blocks = sorted(blocks, key=lambda b: (b.page, b.reading_order))
        if not sorted_blocks:
            return []

        chunks: list[Chunk] = []
        chunk_idx = 0

        current_blocks: list[Block] = []
        current_tokens               = 0
        current_section_id: str | None = None

        def flush(reason: str) -> None:
            nonlocal chunk_idx, current_blocks, current_tokens, current_section_id
            if not current_blocks:
                return
            chunk = self._build_chunk(
                current_blocks, doc_id=doc_id, chunk_idx=chunk_idx,
                chunk_type=reason,
            )
            chunks.append(chunk)
            chunk_idx += 1
            current_blocks = []
            current_tokens = 0
            current_section_id = None

        for b in sorted_blocks:
            # Skip running headers/footers entirely — they pollute every chunk.
            if b.block_type in (BlockType.HEADER, BlockType.FOOTER):
                continue

            block_tokens = token_count_of(b.text)

            # Section boundary.
            if self.respect_sections and current_blocks:
                if b.section_id != current_section_id:
                    flush("section")

            # Heading: optionally break BEFORE the heading.
            if (self.break_at_headings
                    and b.block_type == BlockType.HEADING
                    and current_blocks):
                flush("heading")

            # Tables / charts: always atomic.
            if ((self.preserve_tables and b.block_type == BlockType.TABLE)
                    or (self.preserve_charts and b.block_type
                         in (BlockType.CHART, BlockType.DIAGRAM))):
                if current_blocks:
                    flush("table_or_chart_break")
                # Emit the table / chart as its own chunk regardless of
                # token count (better to overshoot than slice the structure).
                chunk = self._build_chunk(
                    [b], doc_id=doc_id, chunk_idx=chunk_idx,
                    chunk_type=("table" if b.block_type == BlockType.TABLE
                                  else "chart"),
                )
                chunks.append(chunk)
                chunk_idx += 1
                continue

            # Budget overflow: flush before adding.
            if (current_blocks
                    and (current_tokens + block_tokens) > self.max_tokens):
                flush("token_budget")

            # Open a chunk at a heading — the heading goes IN the chunk
            # when configured.
            if (b.block_type == BlockType.HEADING
                    and not current_blocks
                    and self.include_heading_in_chunk):
                current_blocks.append(b)
                current_tokens += block_tokens
                current_section_id = b.section_id
                continue

            # Normal block accumulation.
            if not current_blocks:
                current_section_id = b.section_id
            current_blocks.append(b)
            current_tokens += block_tokens

        flush("final")

        # Coalesce small adjacent chunks within the same section.
        chunks = self._coalesce_small(chunks)
        # Re-number chunk_ids so they stay sequential after coalescing.
        for i, c in enumerate(chunks):
            c.chunk_id = self._chunk_id(doc_id, i)
        return chunks

    # ── Internals ────────────────────────────────────────────────────────────

    def _build_chunk(
        self, blocks: list[Block], doc_id: str | None,
        chunk_idx: int, chunk_type: str,
    ) -> Chunk:
        text = self._render_chunk_text(blocks)
        pages = [b.page for b in blocks if b.page > 0]
        page_range = (min(pages) if pages else 0,
                      max(pages) if pages else 0)
        first = blocks[0]
        return Chunk(
            chunk_id     = self._chunk_id(doc_id, chunk_idx),
            doc_id       = doc_id,
            block_ids    = [b.block_id for b in blocks],
            section_id   = first.section_id,
            section_path = list(first.section_path),
            page_range   = page_range,
            text         = text,
            token_count  = token_count_of(text),
            chunk_type   = chunk_type,
            metadata     = self._chunk_metadata(blocks),
        )

    def _render_chunk_text(self, blocks: list[Block]) -> str:
        """Render the chunk's text by concatenating blocks in reading order
        with structure-preserving separators.

        Headings get a leading hash so retrieval-time prompts can see the
        section context. Tables stay in their already-pipe-rendered form
        from ``Block.derive_text``. Plain paragraphs are joined with a
        blank line.
        """
        parts: list[str] = []
        for b in blocks:
            if not b.text:
                continue
            if b.block_type == BlockType.HEADING:
                parts.append(f"# {b.text.strip()}")
            elif b.block_type == BlockType.TABLE:
                title = b.content.get("title") if isinstance(b.content, dict) \
                        else ""
                if title:
                    parts.append(f"[TABLE: {title}]\n{b.text}")
                else:
                    parts.append(f"[TABLE]\n{b.text}")
            elif b.block_type in (BlockType.CHART, BlockType.DIAGRAM):
                parts.append(f"[CHART]\n{b.text}")
            else:
                parts.append(b.text)
        return "\n\n".join(parts).strip()

    def _chunk_metadata(self, blocks: list[Block]) -> dict:
        types: dict[str, int] = {}
        for b in blocks:
            types[b.block_type] = types.get(b.block_type, 0) + 1
        return {
            "block_count":   len(blocks),
            "type_counts":   types,
            "section_id":    blocks[0].section_id,
            "section_path":  blocks[0].section_path,
            "has_table":     any(b.block_type == BlockType.TABLE
                                 for b in blocks),
            "has_chart":     any(b.block_type in (BlockType.CHART,
                                                    BlockType.DIAGRAM)
                                 for b in blocks),
        }

    def _coalesce_small(self, chunks: list[Chunk]) -> list[Chunk]:
        """Merge a small chunk with the next chunk when both are in the
        same section AND the result stays under ``max_tokens``.

        A small chunk is one below ``min_tokens``. Tables / charts are
        atomic and never merged.
        """
        if self.min_tokens <= 0 or not chunks:
            return chunks
        merged: list[Chunk] = []
        i = 0
        while i < len(chunks):
            c = chunks[i]
            atomic = c.chunk_type in ("table", "chart")
            if (not atomic and c.token_count < self.min_tokens
                    and i + 1 < len(chunks)):
                nxt = chunks[i + 1]
                same_section = (
                    not self.respect_sections
                    or c.section_id == nxt.section_id
                )
                fits = (c.token_count + nxt.token_count) <= self.max_tokens
                if same_section and fits and nxt.chunk_type not in (
                    "table", "chart",
                ):
                    merged.append(self._merge(c, nxt))
                    i += 2
                    continue
            merged.append(c)
            i += 1
        return merged

    def _merge(self, a: Chunk, b: Chunk) -> Chunk:
        return Chunk(
            chunk_id     = a.chunk_id,            # renamed by caller
            doc_id       = a.doc_id,
            block_ids    = a.block_ids + b.block_ids,
            section_id   = a.section_id or b.section_id,
            section_path = a.section_path or b.section_path,
            page_range   = (min(a.page_range[0], b.page_range[0]),
                              max(a.page_range[1], b.page_range[1])),
            text         = (a.text + "\n\n" + b.text).strip(),
            token_count  = a.token_count + b.token_count,
            chunk_type   = "mixed",
            metadata     = {
                "block_count":  len(a.block_ids) + len(b.block_ids),
                "merged_from":  [a.chunk_type, b.chunk_type],
                "section_id":   a.section_id or b.section_id,
                "section_path": a.section_path or b.section_path,
                "has_table":    bool(a.metadata.get("has_table")
                                       or b.metadata.get("has_table")),
                "has_chart":    bool(a.metadata.get("has_chart")
                                       or b.metadata.get("has_chart")),
            },
        )

    def _chunk_id(self, doc_id: str | None, idx: int) -> str:
        prefix = doc_id or "doc"
        return f"{prefix}__c{idx:04d}"


# ── Token counting (project-shared estimate) ─────────────────────────────────

def token_count_of(text: str) -> int:
    """Rough token count. The retrieval path doesn't need exact counts;
    callers that DO can replace this with a tokenizer-backed function."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / config.CHARS_PER_TOKEN)))


__all__ = ["LayoutAwareChunker", "token_count_of"]
