"""
Tunables for block_index.

Paths and budgets live here so a single change re-tunes the whole layer.
"""

from __future__ import annotations

import os

# ── Paths ────────────────────────────────────────────────────────────────────
DEFAULT_OUTPUT_DIR        = "block_index/output"
BLOCKS_JSON_NAME          = "blocks.json"            # flat index of every block
PAGES_DIR_NAME            = "by_page"                # per-page block lists
CHUNKS_JSON_NAME          = "chunks.json"
HEADINGS_INDEX_NAME       = "headings.json"          # fast lookup: heading_text → block_id
SECTIONS_INDEX_NAME       = "sections.json"          # section_id → block_ids

# ── Layout-aware chunking ────────────────────────────────────────────────────
# Token-based budget, NOT character count. We estimate tokens at
# ``CHARS_PER_TOKEN`` chars / token (English average). For an exact
# count, plug a tokenizer into ``chunker.token_count_of``.
MAX_TOKENS_PER_CHUNK      = 800
MIN_TOKENS_PER_CHUNK      = 50           # below this we MERGE with the next chunk if same section
CHARS_PER_TOKEN           = 4.0

# Behaviour flags. The chunker NEVER slices a block. It MAY emit a chunk
# longer than MAX_TOKENS when a single block (typically a table) is
# larger than the budget — that's preferable to breaking the table.
RESPECT_SECTIONS          = True
BREAK_AT_HEADINGS         = True
PRESERVE_TABLES           = True         # a TABLE is always its own chunk
PRESERVE_CHARTS           = True         # a CHART / DIAGRAM is always its own chunk
INCLUDE_HEADING_IN_CHUNK  = True         # a section chunk starts with its heading block

# ── Heading detection (fallback when layout detector didn't emit HEADING) ────
# Used by the builder when neither region_router nor tree_index labelled a
# block as a heading. Conservative — false positives hurt chunking more
# than false negatives.
HEADING_MAX_WORDS         = 12
HEADING_MAX_CHARS         = 80

# ── Coordinate-aware retrieval ───────────────────────────────────────────────
# Default IoU threshold when filtering blocks by region bbox.
SPATIAL_FILTER_MIN_IOU    = 0.1

# ── Search ───────────────────────────────────────────────────────────────────
DEFAULT_TOP_K             = 20
# Stopwords stripped from queries before keyword scoring. Tiny on
# purpose — domain matters more than English coverage.
QUERY_STOPWORDS: set[str] = {
    "the", "a", "an", "of", "in", "on", "for", "to", "and", "or",
    "is", "was", "are", "were", "be", "by", "with", "as", "at",
    "it", "this", "that", "these", "those", "what", "which",
}

# ── Persistence ──────────────────────────────────────────────────────────────
INDENT_JSON               = 2

# Treat env var as the runtime override.
def output_dir() -> str:
    return os.environ.get("BLOCK_INDEX_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)
