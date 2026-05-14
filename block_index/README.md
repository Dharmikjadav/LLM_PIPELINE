# block_index

Hierarchical + block-level + layout-aware PageIndex layer.

Adds the block-level retrieval surface that the existing `tree_index`
(section-level) and `region_router` (per-page regions) leave for the
caller. Every block carries the full architecture-spec metadata, the
retrieval API supports every filter mode, and chunking respects
sections + tables + headings.

## Constraint compliance

| Constraint | Where it's enforced |
|---|---|
| NO flattening | `Block.content` keeps structured payload (table cells, chart key-values, text lines with word bboxes). `Block.text` is a DERIVED view only — never replaces content. |
| Hierarchical indexing | Each block carries `hierarchy_level` + `section_id` + `section_path` derived from `tree_index/`. |
| Block-level indexing | Every region, paragraph, table, chart, heading is its own `Block`. |
| Coordinate-aware retrieval | `BlockRetriever.blocks_in_bbox(page, bbox)` and `filter(bbox=...)`. |
| Metadata-aware retrieval | `filter(types, pages, sections, semantic_labels, min_confidence, column, reading_order_range)`. |
| Layout-aware retrieval | `column`, `reading_order` on every block; `blocks_in_column()` shortcut. |
| Heading-aware retrieval | `find_section_by_heading()`; HEADING blocks get a score boost in `search()`. |
| Table-aware retrieval | `all_tables()` + `tables_containing(query)`; TABLE blocks boosted in `search()`. |
| Section-aware retrieval | `blocks_in_section(section_id)`; filter supports `section_ids=`. |
| Semantic block retrieval | Coarse `semantic_labels` (`kpi`, `financial`, `numeric`, `dated`, `visual`, `heading`, ...). Combine with `hybrid_retrieval` for embedding-based rerank. |

## Block schema (full metadata)

```json
{
  "block_id":        "mydoc__p042__b003",
  "doc_id":          "mydoc",
  "page":            42,
  "block_type":      "table",
  "bbox":            [55.2, 90.0, 540.0, 640.5],
  "page_size":       [595.28, 841.89],
  "column":          0,
  "reading_order":   3,
  "content":         { /* STRUCTURED payload — never flattened */ },
  "text":            "Description | Q1 | Q2 | FY24\nNet Revenue | 1,234 | 1,180 | 4,500\n...",
  "hierarchy_level": 3,
  "section_id":      "002.001",
  "section_path":    ["Financial Statements", "Consolidated P&L"],
  "heading_text":    null,
  "confidence":      0.86,
  "detector":        "doclayout_yolo",
  "provider":        "borderless_engine",
  "semantic_labels": ["financial", "numeric", "table"],
  "ocr_metadata":    {"engine": "paddleocr", "dpi": 300, "avg_line_confidence": 0.96},
  "layout_metadata": {"col_count": 4, "row_count": 3, "n_visual_rows": 5, "multi_line_cells": 1},
  "extras":          {}
}
```

## How blocks get built

The builder reads existing pipeline artifacts. None of them are
modified — block_index is strictly additive.

| Block source | Builder behaviour |
|---|---|
| `output/regions/page_NNN.json` (`region_router`) | Preferred. One block per region; structured content + reading order copied directly. |
| `output/json/page_NNN.json` (`pdf_parser`) | Fallback. Layout blocks become TEXT/HEADING blocks; `table_engine` JSONs become TABLE blocks; `vision_engine` JSONs become CHART/FIGURE blocks. |
| `tree_index/output/tree_index.json` | Section resolver. Each block gets `section_id`, `section_path`, `hierarchy_level` for the deepest tree node covering its page. |

Run it:

```bat
python -m block_index.run_indexer build ^
    --pages-dir   output ^
    --tables-dir  table_engine/output ^
    --vision-dir  vision_engine/output ^
    --regions-dir output/regions ^
    --tree-path   tree_index/output/tree_index.json ^
    --doc-id      mydoc ^
    --output      block_index/output ^
    --verbose
```

Output:

```
block_index/output/
├── blocks.json             # flat list of every block
├── by_page/page_NNN.json   # per-page block lists
├── headings.json           # heading_text → block_ids
├── sections.json           # section_id → block_ids
└── chunks.json             # produced by the chunk subcommand
```

## Retrieval API

```python
from block_index import BlockStore, BlockRetriever, BlockType

store     = BlockStore.load("block_index/output", doc_id="mydoc")
retriever = BlockRetriever(store)

# Metadata filter — coordinate-aware.
blocks = retriever.filter(
    types=[BlockType.TABLE, BlockType.CHART],
    pages=[22, 23],
    section_ids=["002.001"],
    semantic_labels=["financial"],
    bbox=[50, 90, 540, 600],   # IoU ≥ 0.1
    min_confidence=0.5,
    exclude_headers_footers=True,
)

# Keyword search restricted by filter.
hits = retriever.search(
    "asia revenue growth",
    types=[BlockType.TABLE, BlockType.TEXT],
    sections=["002.001"],
    top_k=10,
)
for h in hits:
    print(h.score, h.block.block_type, h.block.text[:80])

# Heading-aware navigation.
heading_blocks = retriever.find_section_by_heading("consolidated p&l")
section_id = heading_blocks[0].section_id
section_blocks = retriever.blocks_in_section(section_id)

# Coordinate-aware retrieval.
top_of_page = retriever.blocks_in_bbox(22, bbox=[0, 0, 595, 200])
left_column = retriever.blocks_in_column(22, column=0)

# Table-aware.
all_tables = retriever.all_tables(sections=["002.001"])
matching_tables = retriever.tables_containing("ebitda margin")
```

## Layout-aware chunking

```python
from block_index import LayoutAwareChunker

chunker = LayoutAwareChunker(
    max_tokens=800,
    respect_sections=True,
    break_at_headings=True,
    preserve_tables=True,
    preserve_charts=True,
    include_heading_in_chunk=True,
)

chunks = chunker.chunk_store(store)
for c in chunks:
    print(c.chunk_id, c.chunk_type, c.section_path, c.token_count)
```

Guarantees (from `chunker.py`):

| Guarantee | Why |
|---|---|
| A block is NEVER split | We don't break paragraphs / cells / chart key-values in half. |
| A table is its own chunk | `preserve_tables` ensures the table cells stay together. May exceed `max_tokens` — that's preferable to corrupting the table. |
| Charts/diagrams atomic | Same reasoning, `preserve_charts=True`. |
| Section boundaries respected | `respect_sections=True` flushes a chunk when `section_id` changes. |
| Headings open new chunks | `break_at_headings=True`; the heading is included IN the new chunk. |
| Small adjacent chunks merge | A chunk below `min_tokens` merges with the next chunk IF they share a section AND the result stays under `max_tokens`. Atomic tables/charts never merge. |

Run as a CLI step:

```bat
python -m block_index.run_indexer chunk --output block_index/output --max-tokens 800
```

## Docling chunking (optional)

```bat
pip install docling
```

```python
from block_index import DoclingChunker
chunker = DoclingChunker(doc_id="mydoc", max_tokens=800)
chunks  = chunker.chunk_pdf("input.pdf")   # uses Docling HybridChunker end-to-end
```

`DoclingChunker.chunk_pdf` runs Docling's whole pipeline (layout +
tables + reading order + HybridChunker). When Docling isn't
installed, the call surface prints a warning and returns an empty
list; the project keeps using `LayoutAwareChunker` via the same API
shape.

`DoclingChunker.chunk_blocks` falls back to `LayoutAwareChunker`
because Docling needs a DoclingDocument as input, not arbitrary
`Block` lists.

## How this slots into the existing pipeline

```
   pdf_parser ─┐
   table_eng  ─┤
   vision_eng ─┼─► region_router/regions/  ──┐
   tree_index ────────────────────────────────┼──► block_index/
                                              │      ├── blocks.json       (every block + full metadata)
                                              │      ├── by_page/          (per-page lookup)
                                              │      ├── headings.json     (heading → block_id)
                                              │      ├── sections.json     (section → block_ids)
                                              │      └── chunks.json       (layout-aware chunks)
                                              │
                                              └──►  retrieval / chunking / qa_engine
```

Existing consumers (`tree_search`, `qa_engine.context.assembler`, the
unified-page merge, `kpi_engine`) keep working unchanged. `block_index`
is opt-in.

## Offline compliance

The package activates `lib.offline_guard.activate_offline_mode()` on
import, so HuggingFace + transformers + Docling all stay offline. The
core builder + retriever + chunker have NO external deps beyond the
stdlib + the project's own modules.
