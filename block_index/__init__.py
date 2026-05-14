"""
block_index — hierarchical, block-level, layout-aware PageIndex.

Adds the missing block-level retrieval layer on top of the existing
tree_index (sections) and region_router (per-page regions).

Every block carries the full metadata spec the architecture requires::

    block_type, page, bbox, confidence, hierarchy_level, reading_order,
    semantic_labels, ocr_metadata, layout_metadata, content (structured)

NO flattening: ``Block.content`` is the structured payload (tables as
cells, charts as key-values, text as lines + words with bboxes). The
``text`` field is a derived layout-aware view — never replaces the
structured content.

Public surface
──────────────

  Models:        ``Block``, ``BlockType``, ``Chunk``
  Build:         ``BlockIndexBuilder``, ``SectionResolver``
  Store + cache: ``BlockStore``
  Retrieval:     ``BlockRetriever``, ``BlockHit``
  Chunking:      ``LayoutAwareChunker``, ``DoclingChunker``,
                 ``token_count_of``

See ``block_index/README.md`` for the architecture details.
"""

# Activate offline guards before any heavy import (paddleocr, docling, ...).
from lib.offline_guard import activate_offline_mode
activate_offline_mode()

from block_index.models import Block, BlockType, Chunk
from block_index.builder import BlockIndexBuilder, SectionResolver
from block_index.store import BlockStore
from block_index.retriever import BlockHit, BlockRetriever
from block_index.chunker import LayoutAwareChunker, token_count_of
from block_index.docling_chunker import DoclingChunker

__all__ = [
    # Models
    "Block",
    "BlockType",
    "Chunk",
    # Builder
    "BlockIndexBuilder",
    "SectionResolver",
    # Store
    "BlockStore",
    # Retrieval
    "BlockRetriever",
    "BlockHit",
    # Chunking
    "LayoutAwareChunker",
    "DoclingChunker",
    "token_count_of",
]
