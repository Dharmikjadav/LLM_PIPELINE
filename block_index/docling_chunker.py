"""
Optional Docling-based chunker.

Docling ships a ``HybridChunker`` that respects document structure
(sections, tables, lists) and is the recommended chunker for IBM's
DoclingDocument pipeline. This module wraps it so callers who have
Docling installed can swap it for our layout-aware chunker without
changing the rest of the pipeline.

Two integration shapes:

  - **End-to-end**: ``DoclingChunker.chunk_pdf(pdf_path)`` runs
    Docling's whole pipeline (layout + table + reading order +
    chunking) and returns ``list[Chunk]`` in our shape.

  - **Block re-grouping**: ``DoclingChunker.chunk_blocks(blocks)``
    can't use HybridChunker directly because Docling needs a
    DoclingDocument as input — instead we fall back to the
    LayoutAwareChunker. Documented as a limitation; for true
    semantic-block chunking via Docling, use ``chunk_pdf``.

Install:
    pip install docling
"""

from __future__ import annotations

import warnings
from typing import Any, Iterable

from block_index import config
from block_index.models import Block, BlockType, Chunk
from block_index.chunker import LayoutAwareChunker, token_count_of
from block_index.store import BlockStore


class DoclingChunker:
    """Wrap Docling's HybridChunker.

    Falls back to ``LayoutAwareChunker`` when Docling isn't installed —
    so callers can adopt this class unconditionally and get the better
    chunker when Docling is available.
    """

    name = "docling_hybrid"

    def __init__(
        self,
        doc_id: str | None = None,
        max_tokens: int = config.MAX_TOKENS_PER_CHUNK,
    ) -> None:
        self.doc_id     = doc_id
        self.max_tokens = max_tokens
        self._converter: Any   = None
        self._hybrid:    Any   = None
        self._fallback: LayoutAwareChunker = LayoutAwareChunker(
            max_tokens=max_tokens,
        )

    # ── End-to-end PDF chunking ──────────────────────────────────────────────

    def chunk_pdf(self, pdf_path: str) -> list[Chunk]:
        try:
            converter, hybrid = self._ensure_docling()
        except ImportError as exc:
            warnings.warn(
                f"[block_index/docling] docling not installed: {exc}. "
                "Returning empty chunk list. Use LayoutAwareChunker for "
                "the non-Docling path."
            )
            return []

        try:
            result   = converter.convert(pdf_path)
            document = result.document
        except Exception as exc:
            warnings.warn(f"[block_index/docling] convert failed: {exc}")
            return []

        try:
            iterator = hybrid.chunk(dl_doc=document)
        except TypeError:
            # Older docling API used `doc=` instead of `dl_doc=`.
            try:
                iterator = hybrid.chunk(doc=document)
            except Exception as exc:
                warnings.warn(
                    f"[block_index/docling] HybridChunker.chunk failed: {exc}"
                )
                return []
        except Exception as exc:
            warnings.warn(
                f"[block_index/docling] HybridChunker.chunk failed: {exc}"
            )
            return []

        chunks: list[Chunk] = []
        for i, dchunk in enumerate(iterator):
            # Docling's DocChunk exposes .text and a .meta with origin /
            # headings / etc. We materialise both safely.
            text = getattr(dchunk, "text", "") or ""
            meta = getattr(dchunk, "meta", None)
            section_path: list[str] = []
            page_lo, page_hi = 0, 0
            block_ids: list[str] = []
            try:
                if meta is not None:
                    section_path = list(getattr(meta, "headings", []) or [])
                    origin = getattr(meta, "origin", None)
                    if origin is not None:
                        # Best-effort page range — docling models vary
                        # across releases.
                        page_lo = int(getattr(origin, "page_no", 0) or 0)
                        page_hi = page_lo
                    item_refs = getattr(meta, "doc_items", None) or []
                    block_ids = [str(getattr(it, "self_ref", id(it)))
                                  for it in item_refs]
            except Exception:
                pass

            chunks.append(Chunk(
                chunk_id     = f"{self.doc_id or 'doc'}__dc{i:04d}",
                doc_id       = self.doc_id,
                block_ids    = block_ids,
                section_id   = None,
                section_path = section_path,
                page_range   = (page_lo, page_hi),
                text         = text,
                token_count  = token_count_of(text),
                chunk_type   = "docling_hybrid",
                metadata     = {
                    "source":     "docling_hybrid",
                    "headings":   section_path,
                    "block_count": len(block_ids),
                },
            ))
        return chunks

    # ── Block re-grouping (delegates to LayoutAwareChunker) ──────────────────

    def chunk_blocks(
        self, blocks: Iterable[Block], doc_id: str | None = None,
    ) -> list[Chunk]:
        return self._fallback.chunk_blocks(
            blocks, doc_id=doc_id or self.doc_id,
        )

    def chunk_store(self, store: BlockStore) -> list[Chunk]:
        return self.chunk_blocks(store.blocks(), doc_id=store.doc_id)

    # ── Lazy Docling load ────────────────────────────────────────────────────

    def _ensure_docling(self) -> tuple[Any, Any]:
        if self._converter is not None and self._hybrid is not None:
            return self._converter, self._hybrid
        try:
            from docling.chunking import HybridChunker        # noqa: PLC0415
            from docling.document_converter import (          # noqa: PLC0415
                DocumentConverter,
            )
        except ImportError as exc:
            raise ImportError(
                "DoclingChunker requires docling.\n"
                "Install:  pip install docling\n"
                f"Original ImportError: {exc}"
            ) from exc
        self._converter = DocumentConverter()
        try:
            self._hybrid = HybridChunker(max_tokens=self.max_tokens)
        except TypeError:
            self._hybrid = HybridChunker()
        return self._converter, self._hybrid


__all__ = ["DoclingChunker"]
