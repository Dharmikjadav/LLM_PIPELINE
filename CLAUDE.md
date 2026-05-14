D:\Page_index Mathod\query_engine\parser.py:56: UserWarning: QueryParser: Ollama not reachable at http://localhost:11434
warnings.warn(f"QueryParser: Ollama not reachable at {self.host}")
D:\Page_index Mathod\tree_search\llm_reasoner.py:67: UserWarning: TreeSearch LLM: Ollama not reachable — HTTPConnectionPool(host='localhost', port=11434): Max retries exceeded with url: /api/tags (Caused by NewConnectionError("HTTPConnection(host='localhost', port=11434): Failed to establish a new connection: [WinError 10061] No connection could be made because the target machine actively refused it")). Using scorer-only.
warnings.warn(f"TreeSearch LLM: Ollama not reachable — {exc}. Using scorer-only.")
D:\Page_index Mathod\qa_engine\engine.py:68: UserWarning: [QAEngine] Ollama model 'qwen2.5:3b' not available at http://localhost:11434. Returning NOT_FOUND for all queries.
warnings.warn(

Final Answer: Not found in document.
Source: (none)
Confidence: 0.00# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A fully-local **PageIndex-style Vectorless RAG** system for PDFs: hierarchical tree-based retrieval instead of embeddings, OCR + tables + chart understanding, answers grounded in cited pages. Every LLM call goes to **local Ollama** — no cloud APIs.

Two top-level entry points:

- **`run_pipeline.py`** — indexes a PDF (six stages).
- **`query.py`** — answers a natural-language question against the built index.

## Commands

**Prerequisites** (run once):

```bat
pip install -r pageindex_core/requirements.txt
ollama pull llama3.2            :: text model
ollama pull moondream           :: vision model (or llava — 4x larger)
```

**Full indexing run** (produces everything `query.py` needs):

```bat
python run_pipeline.py --pdf_path input.pdf --auto-vision --enable-ocr --extract-tables --verbose
```

**Ask a question**:

```bat
python query.py --query "..." --model qwen2.5:3b
```

**Debug a single stage** — each module has its own CLI. Useful when you don't want to re-run the full 7-stage pipeline:

```bat
python -m pdf_parser.run_parser       --pdf file.pdf --output output
python -m table_engine.run_engine     --pdf file.pdf
python -m hierarchy_detector.run_detector --input output/json/all_pages.json
python -m tree_index.run_indexer      --hierarchy hierarchy_detector/output/hierarchy.json
python -m vision_engine.run_engine    --pdf file.pdf --render --pages 22 --model llava
python -m kpi_engine.run_extractor    --pages-dir output --tables-dir table_engine/output --output kpi_engine/output --doc-id <slug>
python -m query_engine.run_engine     --query "..."
python -m tree_search.run_searcher    --tree tree_index/output/tree_index.json --query "..."
python -m qa_engine.run_qa            --query "..." --tree tree_index/output/tree_index.json --pages-dir output
```

**Validate edits** (no test suite exists):

```bat
python -m py_compile path\to\file.py
```

**Pre-flight diagnostic** — run after a fresh clone or after any change that touches model defaults / output paths / optional deps. Surfaces missing models, missing Python deps, the optional hybrid retrieval stack, and a summary of the last indexing run's per-stage timings:

```bat
python doctor.py
python doctor.py --check-hybrid    :: CI-friendly fast path (exit 0 = hybrid stack ready)
```

When you change a default model in `*/config.py`, also update the matching list in `doctor.py` (`RECOMMENDED_TEXT` / `RECOMMENDED_VISION` / `RECOMMENDED_QA`) so the diagnostic stays honest.

**Dry-run visual-page detector** (1 s scan, no LLM needed):

```bat
python -c "from vision_engine.utils.visual_density import detect_visual_pages; print(detect_visual_pages('input.pdf'))"
```

**Optional: hybrid semantic re-ranker** — adds BGE-M3 (text) + CLIP (charts) as a re-ranker on top of PageIndex tree search. PageIndex stays primary; embeddings are an in-memory tie-breaker, never persisted. One-time install:

```bat
pip install -r hybrid_retrieval/requirements.txt
```

Then opt in per-query:

```bat
python query.py --query "..." --hybrid --semantic-weight 0.4
```

First query for a doc pays a one-time embedding cost (~3 min on 200 pages, BGE-M3 on CPU); cached for the process lifetime with 30-min idle eviction. Without these deps, `--hybrid` prints an install hint and falls back to PageIndex-only.

**Cross-page reasoning + multi-hop planner** — at indexing time, `run_pipeline.py` writes `output/relationships.json` (lightweight adjacency map of pages, KPIs, tables, images). At query time, comparison and multi-entity queries automatically expand candidates by following these links. A separate opt-in flag enables LLM query decomposition for multi-step questions:

```bat
:: Comparison query: relationship expansion fires automatically
python query.py --query "Compare Asia and Europe revenue in 2023"

:: Multi-step query: planner decomposes into sub-questions (one extra LLM call, ~+5-7s)
python query.py --query "Why did EBITDA margin fall and what mitigation does management discuss?" --multi-hop

:: Skip relationship expansion when you want pure tree-search retrieval
python query.py --query "..." --no-relationships
```

Diagrams (flowcharts, architecture, org charts) flow through the existing vision pipeline; the LLM emits structured `{diagram_type, components, edges, flow_direction}` alongside the existing chart fields, and the QA evidence block renders the graph spec for the model.

## Escape hatches on `run_pipeline.py`

Reach for these when the user reports slowness or hangs:

| Flag                                 | Effect                                                                          |
| ------------------------------------ | ------------------------------------------------------------------------------- |
| `--no-vision`                        | Skip the vision pass entirely — biggest single speedup                          |
| `--no-tree-summary`                  | Skip per-node LLM summaries                                                     |
| `--no-merge`                         | Skip the final `output/unified/` stage                                          |
| `--no-kpis`                          | Skip the KPI extraction stage                                                   |
| `--tree-builder {auto,toc,headings}` | `auto` tries the TOC-first builder (pageindex_core) then falls back to headings |
| `--vision-pages 22,23`               | Explicit page list — overrides auto-detection                                   |
| `--vision-model moondream`           | 4× faster than llava, much less RAM                                             |

## Architecture — a DAG of on-disk artefacts

Each stage reads from the previous stage's JSON. These paths are contracts.

```
   input.pdf
       │
       ▼
   pdf_parser   ──►  output/json/page_NNN.json
                    output/json/all_pages.json
                    (text + PaddleOCR for scanned pages + pdfplumber tables + images)
       │
       ├────────────────────────────┐
       ▼                            ▼
   table_engine                 hierarchy_detector
   ──► table_engine/output/     ──► hierarchy_detector/output/hierarchy.json
       json/tbl_pNNN_*.json         (heading-font path, legacy fallback)
                                        │
                                        ▼
                              tree_index
                              ──► tree_index/output/tree_index.json
                                  TWO builders produce the SAME shape:
                                   (a) build()           ← hierarchy.json (legacy)
                                   (b) build_from_pdf()  ← pageindex_core
                                       (ported from VectifyAI/PageIndex — TOC-first,
                                        verify_toc + fix_incorrect_toc + large-node split)
       │
       ▼
   vision_engine.analyze_pdf_auto(pdf)
   ──► vision_engine/output/json/img_pNNN_render.json
       (visual_density.py pre-filters pages; llava only runs where charts exist)
       │
       ▼
   pipeline/page_merger.merge_all_pages()
   ──► output/unified/page_NNN.json
       (reuses qa_engine's enrich_page offline)
       │
       ▼
   kpi_engine.engine.extract_kpis()
   ──► kpi_engine/output/json/all_kpis.json
       kpi_engine/output/json/by_page/p_NNN.json
       kpi_engine/output/summary.json
       (heuristic-only Phase 1: catalog-driven KPI extraction
        from pdf_parser raw_text + table_engine tables; no LLM)
```

**Query flow** (`query.py`):

```
   query text
       │
       ▼
   query_engine.QueryEngine().analyze()            → QueryIntent (intent + keywords + entities)
       ▼
   tree_search.TreeSearcher().search(intent,       → SearchResult (selected nodes + confidence)
       tree_path="tree_index/output/tree_index.json")
       ▼
   qa_engine.QAEngine().answer_from_search_result(
       search, intent, pages_dir, tables_dir, images_dir)   → QAResponse
         │
         ├─ enrich_page() reads all three output dirs above
         ├─ ContextAssembler applies budget (50% tables / 25% text / 25% images,
         │   +20% shifted to images on chart-keyword queries)
         └─ UNIFIED_SYSTEM_PROMPT in qa_engine/llm/prompts.py
             (one prompt for every model; output format: Final Answer / Source / Confidence)
```

## Key architectural facts that are non-obvious from reading a single file

1. **`qa_engine/context/page_loader.py::enrich_page()` is the canonical merger.** Both the online QA path (`qa_engine.QAEngine.answer_from_search_result`) and the offline `pipeline/page_merger.merge_all_pages()` call it — it's the one place that knows how to stitch pdf_parser + table_engine + vision_engine outputs into a single page view. When adding new evidence types, extend this function rather than duplicating the logic.

2. **`tree_index/output/tree_index.json` has a fixed shape** that `tree_search/` and `qa_engine/` depend on: `{total_pages, node_count, children: [{node_id, title, start_page, end_page, children, tables, images, metadata}]}`. Both tree builders (`TreeIndexer.build()` from heading detection, and `TreeIndexer.build_from_pdf()` via `pageindex_core`) emit this shape. `pageindex_core/adapter.py::to_tree_index_format()` handles the conversion from VectifyAI's `{start_index, end_index, nodes}` output.

3. **Two model-name conventions coexist.** Raw-HTTP modules (`pdf_parser`, `hierarchy_detector`, `tree_index`, `query_engine`, `tree_search`, `qa_engine`, `vision_engine`) use bare Ollama tags: `"llama3.2"`. `pageindex_core` uses litellm and needs `"ollama/llama3.2"` — but `pageindex_core/utils.py::_ollamify()` adds the prefix automatically, so **always pass bare names** at the call sites; the conversion is internal.

4. **Output directories are hard-coded in many places.** Renaming any path in the DAG above requires sweeping updates to `qa_engine/context/page_loader.py` (the glob patterns) and every `--*-dir` default across `run_pipeline.py`, `query.py`, and each module's `run_*.py`.

## Ollama is the only LLM backend

- Every module calls `http://localhost:11434` — raw HTTP for most, via litellm inside `pageindex_core` only.
- Override the endpoint with `OLLAMA_API_BASE` env var (picked up by pageindex_core) or the per-module `--host` flag.
- **Never introduce OpenAI/Anthropic/cloud API paths.** The product requirement is fully local.

## Shared prompt + "Not found" sentinel

- `qa_engine/llm/prompts.py::_SYSTEM_PROMPT` is the project-wide unified system prompt. It hard-codes the answer format (`Final Answer / Source / Confidence`) and the `"Not found in document."` sentinel.
- If you change the sentinel in `qa_engine/config.py::NOT_FOUND_PHRASE`, also update the per-model user templates in the same `prompts.py`; otherwise `qa_engine/processors/answer_parser.py::score_answer_quality()` won't detect the not-found case and confidence scores will misreport.

## Environments & requirements

- `venv/` at repo root is the main environment.
- `pdf_parser/venv/` is intentionally separate because PaddleOCR's dependencies conflict with other modules.
- Per-module `requirements.txt` live in `pdf_parser/`, `table_engine/`, `vision_engine/`, `qa_engine/`, `pageindex_core/`. **No root-level `requirements.txt`** — install per module as needed.
