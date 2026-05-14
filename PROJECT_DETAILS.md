# PageIndex Vectorless RAG — Project Details

A single-document overview of every module, command, artefact, and library in
this repository. Generated from the actual code/config in the repo, not from
external assumptions.

---

## 1. What this project is

A **fully-local, vectorless RAG system for long PDFs**. It builds a
hierarchical Table-of-Contents tree of a document and reasons over the tree
with a local Ollama LLM, instead of doing similarity search over chunked
embeddings. Answers cite specific pages, tables, and charts.

- No vector database
- No chunking
- No cloud APIs (every LLM call → `http://localhost:11434`)
- Answers in a fixed format: `Final Answer / Source / Confidence`
- Sentinel `"Not found in document."` when the answer truly isn't there

---

## 2. Pipeline DAG (on-disk artefact contracts)

Each stage reads from the previous stage's JSON. These paths are contracts —
renaming any of them requires sweeping updates across modules.

```
   input.pdf
       │
       ▼
   pdf_parser           ──►  output/json/page_NNN.json
                             output/json/all_pages.json
                             (text + PaddleOCR for scanned pages
                              + pdfplumber tables + page images)
       │
       ├──────────────────────────────┐
       ▼                              ▼
   table_engine                   hierarchy_detector
   ──► table_engine/output/       ──► hierarchy_detector/output/hierarchy.json
       json/tbl_pNNN_*.json           (heading-font path, legacy fallback)
                                          │
                                          ▼
                                  tree_index
                                  ──► tree_index/output/tree_index.json
                                      (TWO builders, one shape:
                                        a) build()           ← hierarchy.json
                                        b) build_from_pdf()  ← pageindex_core
                                           TOC-first, ported from
                                           VectifyAI/PageIndex)
       │
       ▼
   vision_engine.analyze_pdf_auto(pdf)
   ──► vision_engine/output/json/img_pNNN_render.json
       (visual_density.py pre-filters pages;
        llava/moondream only runs where charts exist)
       │
       ▼
   pipeline/page_merger.merge_all_pages()
   ──► output/unified/page_NNN.json
       (reuses qa_engine.context.page_loader.enrich_page offline)
       │
       ▼
   kpi_engine.engine.extract_kpis()
   ──► kpi_engine/output/json/all_kpis.json
       kpi_engine/output/json/by_page/p_NNN.json
       kpi_engine/output/summary.json
       (heuristic-only Phase 1 — no LLM)
```

**Query flow** (`query.py`):

```
   query text
       │
       ▼
   query_engine.QueryEngine().analyze()         → QueryIntent
       ▼                                           (intent + keywords + entities)
   tree_search.TreeSearcher().search(intent, …) → SearchResult
       ▼                                           (selected nodes + confidence)
   qa_engine.QAEngine().answer_from_search_result(...)  → QAResponse
         │
         ├── enrich_page() merges pdf/tables/vision outputs
         ├── ContextAssembler applies token budget
         │     (50% tables / 25% text / 25% images;
         │      +20% shifted to images on chart-keyword queries)
         └── UNIFIED_SYSTEM_PROMPT in qa_engine/llm/prompts.py
             produces: Final Answer / Source / Confidence
```

---

## 3. Module catalogue

### Entry points (top of repo)

| File | Purpose |
| --- | --- |
| [run_pipeline.py](run_pipeline.py) | 6-stage indexing pipeline (PDF → tree + per-page artefacts) |
| [query.py](query.py) | Answer a natural-language question from the built index |
| [doctor.py](doctor.py) | Pre-flight diagnostic (models, deps, hybrid stack, last-run timings) |
| [setup_ollama.py](setup_ollama.py) | Pull recommended Ollama models (auto-tier or explicit) |
| [tree_inspect.py](tree_inspect.py) | Print / filter / interactively walk `tree_index.json` |
| [corpus_inspect.py](corpus_inspect.py) | Inspect a multi-PDF corpus run |
| [migrate_to_mongo.py](migrate_to_mongo.py) | One-off migration of artefacts into MongoDB |
| [api_server.py](api_server.py) | FastAPI HTTP server exposing query / index endpoints |

### Pipeline modules

| Module | Purpose | CLI | Output |
| --- | --- | --- | --- |
| [pdf_parser/](pdf_parser/) | Text + PaddleOCR + pdfplumber tables + page images | `python -m pdf_parser.run_parser` | `output/json/page_NNN.json`, `all_pages.json` |
| [table_engine/](table_engine/) | Camelot + pdfplumber + OCR table extraction | `python -m table_engine.run_engine` | `table_engine/output/json/tbl_pNNN_*.json` |
| [hierarchy_detector/](hierarchy_detector/) | Heading-font hierarchy (legacy / fallback) | `python -m hierarchy_detector.run_detector` | `hierarchy_detector/output/hierarchy.json` |
| [pageindex_core/](pageindex_core/) | TOC-first tree builder (port of VectifyAI/PageIndex, via litellm) | invoked from `tree_index` | feeds tree_index |
| [tree_index/](tree_index/) | Builds the canonical `tree_index.json` (either path) | `python -m tree_index.run_indexer` | `tree_index/output/tree_index.json` |
| [vision_engine/](vision_engine/) | llava / moondream chart, diagram, and KPI extraction; visual-density pre-filter | `python -m vision_engine.run_engine` | `vision_engine/output/json/img_pNNN_render.json` |
| [pipeline/](pipeline/) | `page_merger` produces unified per-page view | called by `run_pipeline.py` | `output/unified/page_NNN.json` |
| [kpi_engine/](kpi_engine/) | Heuristic KPI extractor (catalog-driven, no LLM) — see [kpi_engine/README.md](kpi_engine/README.md) | `python -m kpi_engine.run_extractor` | `kpi_engine/output/json/all_kpis.json` + `by_page/`, `summary.json` |
| [relationship_engine/](relationship_engine/) | Builds `output/relationships.json` adjacency map (pages ↔ KPIs ↔ tables ↔ images) | `python -m relationship_engine.run_builder` | `output/relationships.json` |

### Query-time modules

| Module | Purpose | CLI |
| --- | --- | --- |
| [query_engine/](query_engine/) | Parse user query → intent + keywords + entities + synonyms | `python -m query_engine.run_engine` |
| [tree_search/](tree_search/) | Tree-walk retrieval + page-keyword fallback (`page_scanner`) | `python -m tree_search.run_searcher` |
| [qa_engine/](qa_engine/) | Evidence assembly + LLM call + answer parsing | `python -m qa_engine.run_qa` |
| [hybrid_retrieval/](hybrid_retrieval/) | Optional BGE-M3 + CLIP semantic re-ranker (in-memory, never persisted) | `python -m hybrid_retrieval.run_rerank` |

### Shared / infra

| Path | Purpose |
| --- | --- |
| [lib/ollama_client.py](lib/ollama_client.py) | Shared HTTP client (chat / stream / vision base64 / retries / health) |
| [lib/mongo_storage.py](lib/mongo_storage.py) | Optional Mongo persistence layer |
| [lib/metadata_lookup.py](lib/metadata_lookup.py) | Metadata helpers |
| [config/](config/) | Centralised config |
| [tests/](tests/) | Pytest suite, mocked Ollama (~1 s, no server needed) |
| [scripts/](scripts/) | Misc helper scripts |
| [tools/](tools/) | Misc tooling |
| [logs/](logs/) | Per-run JSON logs + Ollama install log |

### Key non-obvious facts

1. `qa_engine/context/page_loader.py::enrich_page()` is the **canonical merger**.
   Both online QA (`QAEngine.answer_from_search_result`) and the offline
   `pipeline/page_merger.merge_all_pages()` call it. Add new evidence types
   here, not in two places.
2. `tree_index/output/tree_index.json` has a **fixed shape** consumed by
   `tree_search/` and `qa_engine/`:
   `{ total_pages, node_count, children: [{ node_id, title, start_page, end_page, children, tables, images, metadata }] }`.
   `pageindex_core/adapter.py::to_tree_index_format()` converts VectifyAI's
   `{start_index, end_index, nodes}` into this shape.
3. **Two model-name conventions coexist.** Raw-HTTP modules (everything
   except `pageindex_core`) use bare Ollama tags (`"llama3.2"`).
   `pageindex_core` uses litellm and needs `"ollama/llama3.2"`, but
   `pageindex_core/utils.py::_ollamify()` adds the prefix automatically —
   always pass bare names at call sites.
4. Output directories are **hard-coded in many places**. Renaming any path
   requires sweeping `qa_engine/context/page_loader.py` glob patterns plus
   every `--*-dir` default in `run_pipeline.py`, `query.py`, and each
   module's `run_*.py`.
5. `qa_engine/llm/prompts.py::_SYSTEM_PROMPT` is project-wide. It hard-codes
   the answer format and the `"Not found in document."` sentinel. If you
   change `qa_engine/config.py::NOT_FOUND_PHRASE`, also update the per-model
   user templates in `prompts.py` or `score_answer_quality()` will misreport.

---

## 4. Commands

### Indexing

```bat
python run_pipeline.py --pdf_path input.pdf --auto-vision --enable-ocr --extract-tables --verbose
```

Speed escape hatches:

| Flag | Effect |
| --- | --- |
| `--fast-index` | Page classifier + only run heavy extractors where needed (≈10× speedup) |
| `--from-cache` | Skip stages whose `_done_<stage>.json` marker matches the PDF size+mtime |
| `--no-vision` | Skip vision pass entirely (biggest single speedup) |
| `--no-tree-summary` | Skip per-node LLM summaries |
| `--no-merge` | Skip the final `output/unified/` stage |
| `--no-kpis` | Skip KPI extraction |
| `--tree-builder {auto,toc,headings}` | `auto` tries TOC-first then falls back to headings |
| `--vision-pages 22,23` | Explicit page list — overrides auto-detection |
| `--vision-model moondream` | 4× faster than llava, much less RAM |
| `--vision-timeout 600` | Bump per-page timeout (default: 300s llava, 180s moondream) |
| `--no-classify` | Disable the page classifier |

### Querying

```bat
python query.py --query "What was Q4 revenue?" --model qwen2.5:3b
python query.py --query "..." --hybrid --semantic-weight 0.4
python query.py --query "Compare Asia and Europe revenue in 2023"
python query.py --query "Why did EBITDA margin fall?" --multi-hop
python query.py --query "..." --no-relationships
```

### Diagnostics

```bat
python doctor.py
python doctor.py --check-hybrid
python -c "from pdf_parser.page_classifier import load_classification, summarize_classification; cls = load_classification('output'); print(summarize_classification(list(cls.values())) if cls else 'no classification')"
python -c "from vision_engine.utils.visual_density import detect_visual_pages; print(detect_visual_pages('input.pdf'))"
```

### Per-stage CLIs

```bat
python -m pdf_parser.run_parser           --pdf file.pdf --output output
python -m table_engine.run_engine         --pdf file.pdf
python -m hierarchy_detector.run_detector --input output/json/all_pages.json
python -m tree_index.run_indexer          --hierarchy hierarchy_detector/output/hierarchy.json
python -m vision_engine.run_engine        --pdf file.pdf --render --pages 22 --model llava
python -m kpi_engine.run_extractor        --pages-dir output --tables-dir table_engine/output --output kpi_engine/output --doc-id <slug>
python -m query_engine.run_engine         --query "..."
python -m tree_search.run_searcher        --tree tree_index/output/tree_index.json --query "..."
python -m qa_engine.run_qa                --query "..." --tree tree_index/output/tree_index.json --pages-dir output
```

### Validation

```bat
python -m py_compile path\to\file.py
python -m pytest tests/ -v
```

---

## 5. Hardware tiers / Ollama models

| Tier | RAM | Models | Speed | Quality | Pull cmd |
| --- | --- | --- | --- | --- | --- |
| Minimal | 8 GB | `llama3.2` + `moondream` | Fast | Decent | `python setup_ollama.py --tier minimal` (~3.7 GB) |
| Balanced (recommended) | 12 GB | `llama3.2` + `moondream` + `qwen2.5:3b` | Medium | Good | `python setup_ollama.py --tier balanced` (~6.7 GB) |
| Full | 24 GB+ | `llama3.2` + `qwen3.5:9b` + `llava` + `moondream` | Slow | Best | `python setup_ollama.py --tier full` (~15 GB) |

`setup_ollama.py` reads RAM (psutil) and GPU VRAM (nvidia-smi) and picks
`full` if ≥12 GB GPU or ≥24 GB RAM, `balanced` if ≥12 GB RAM, else `minimal`.

Roles:

- **`llama3.2`** (2 GB) — fast text reasoning for tree building / hierarchy
- **`qwen2.5:3b` / `qwen3.5:9b`** — better instruction following + cleaner JSON for QA
- **`moondream`** (1.7 GB) — tiny VLM, ~4× faster than llava on CPU
- **`llava`** (4.7 GB) — higher-quality chart reading; needs ≥16 GB RAM

---

## 6. Output / artefact directories

After a full run, these are recreated automatically:

```
output/                            # pdf_parser
  json/
    page_NNN.json
    all_pages.json
  unified/
    page_NNN.json                  # merged per-page view (pipeline/page_merger)
  relationships.json               # relationship_engine adjacency map

table_engine/output/json/
  tbl_pNNN_*.json

hierarchy_detector/output/
  hierarchy.json

tree_index/output/
  tree_index.json

vision_engine/output/json/
  img_pNNN_render.json

kpi_engine/output/
  json/all_kpis.json
  json/by_page/p_NNN.json
  summary.json
```

Cache markers (`_done_<stage>.json`) are pinned to the PDF's size + mtime;
`--from-cache` reuses any stage whose marker still matches.

---

## 7. Library / dependency catalogue

There is **no root-level requirements.txt by design**. Each module ships its
own `requirements.txt` because PaddleOCR's deps conflict with other modules,
and the hybrid stack is a heavy opt-in.

### `pdf_parser/requirements.txt`

| Package | Pin | Used for |
| --- | --- | --- |
| `pymupdf` | ≥1.23.0 | Fast PDF text + image rendering |
| `pdfplumber` | ≥0.10.0 | Table extraction (lattice + stream) |
| `pdf2image` | ≥1.16.0 | Page rasterisation for OCR / vision |
| `Pillow` | ≥10.0.0 | Image I/O |
| `tqdm` | ≥4.65.0 | Progress bars |

`pdf_parser/` lives in its **own venv** (`pdf_parser/venv/`) because PaddleOCR
3.x has dependency conflicts with the rest of the project. PaddleOCR is
loaded lazily; OCR failures are non-fatal.

### `table_engine/requirements.txt`

| Package | Pin | Used for |
| --- | --- | --- |
| `camelot-py[cv]` | ≥0.11.0 | Lattice + stream table extraction |
| `opencv-python-headless` | ≥4.8.0 | Image processing (camelot dep) |
| `pandas` | ≥2.0.0 | Tabular data handling |
| `ghostscript` | ≥0.7 | Camelot's lattice mode requires Ghostscript |

### `vision_engine/requirements.txt`

| Package | Pin | Used for |
| --- | --- | --- |
| `Pillow` | ≥10.0.0 | Image I/O for chart pages |
| `requests` | ≥2.31.0 | Raw Ollama HTTP for vision models |

### `qa_engine/requirements.txt`

| Package | Pin | Used for |
| --- | --- | --- |
| `requests` | ≥2.31.0 | Raw Ollama HTTP |

(Intentionally minimal — qa_engine relies on stdlib + the shared
`lib/ollama_client.py`.)

### `pageindex_core/requirements.txt`

| Package | Pin | Used for |
| --- | --- | --- |
| `litellm` | ≥1.50 | LLM abstraction (Ollama via `ollama/<model>` tags) |
| `pyyaml` | ≥6.0 | Config / prompt I/O |
| `pypdf` | ≥4.0 | TOC parsing (successor to deprecated PyPDF2) |
| `pymupdf` | ≥1.26 | PDF reading |
| `python-dotenv` | ≥1.0 | `.env` loading for endpoint overrides |

### `hybrid_retrieval/requirements.txt` (opt-in, ~3 GB on disk)

| Package | Pin | Used for |
| --- | --- | --- |
| `torch` | ≥2.0 | Backbone for embedding models |
| `sentence-transformers` | ≥2.7 | BGE-M3 text embeddings |
| `faiss-cpu` | ≥1.7.4 | In-memory ANN |
| `huggingface_hub` | ≥0.20 | Model download (offline-cached after first use) |
| `Pillow` | ≥10.0 | CLIP image embeddings |

First query on a doc pays a one-time embedding cost (~3 min on 200 pages on
CPU). Cached for the process lifetime, 30-min idle eviction. **Never
persisted to disk** — PageIndex stays primary, embeddings are an in-memory
tie-breaker.

### `api_requirements.txt`

| Package | Pin | Used for |
| --- | --- | --- |
| `fastapi` | ≥0.110 | HTTP server |
| `uvicorn[standard]` | ≥0.27 | ASGI runner |
| `python-multipart` | ≥0.0.9 | File-upload handling |

### `pyproject.toml`

Project-wide pytest config only — there is no `setup.py` / build spec at
repo root. Pytest filterwarnings are tuned to silence intentional
`UserWarning`s the test suite triggers (Ollama-down, model-missing, HTTP-5xx).

---

## 8. Environment & offline guarantees

- **Primary venv:** `.venv/` at repo root.
- **Separate venv:** `pdf_parser/venv/` (isolated because of PaddleOCR
  dependency conflicts).
- **Ollama:** every LLM call goes to `http://localhost:11434`. Override via
  `OLLAMA_API_BASE` env var (picked up by `pageindex_core` / litellm) or the
  per-module `--host` flag.
- **Telemetry:** `LITELLM_DISABLE_TELEMETRY=True`, `HF_HUB_OFFLINE=1`,
  PaddleOCR uses cached models from `~/.paddlex/`.
- **Verification:** disconnect the network and run
  `python run_pipeline.py --pdf_path doc.pdf --fast-tree --no-vision --verbose` —
  it should still complete.

**Never introduce OpenAI / Anthropic / cloud API paths.** The product
requirement is fully local.

---

## 9. Tests

Pytest suite with mocked Ollama responses, no real server, no internet, runs
in well under a second.

```bat
pip install pytest
python -m pytest tests/ -v
```

20 tests cover `lib/ollama_client.py` (health check, model list, chat, vision
base64, JSON-mode passthrough, retry on 5xx, default loopback IP) and the
three migrated modules (`query_engine.parser`, `tree_index.summarizer`,
`hierarchy_detector.llm_analyzer`) — confirming each delegates to the shared
client and that `is_available()` is cached after the first hit.

Add a test by dropping `test_*.py` in `tests/` and using fixtures from
[tests/conftest.py](tests/conftest.py): `fake_tags_response`,
`fake_chat_response`, `fake_chat_json_response`, `patched_requests`.

---

## 10. Troubleshooting (common failure modes)

| Symptom | Fix |
| --- | --- |
| "Ollama not reachable" | `ollama serve` in a separate terminal, then `python doctor.py` |
| "Failed to extract JSON" during tree build | Text model too small — `--text-model qwen3.5:9b` or `--tree-builder headings` |
| "Ollama timed out" on vision | `--vision-model moondream` (4× faster) or `--vision-timeout 900` |
| Wrong page retrieved → "Not found in document." | Run with `--verbose`, check for `[page_scanner] added N keyword page(s)`. Add synonyms to `query_engine/entity_extractor.py::_SYNONYMS` |
| OCR errors (paddlepaddle 3.x runtime bug on Windows) | Non-fatal; downgrade `pip install "paddlepaddle==3.0.0" --force-reinstall` |

---

## 11. Acknowledgements

- The TOC-first builder in [pageindex_core/](pageindex_core/) is a port of
  [VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex) (MIT),
  adapted to run on local Ollama via litellm.
- Tree retrieval scoring + multi-hop reasoning extend that approach with a
  deterministic page-text keyword fallback (`tree_search/page_scanner.py`)
  for cases where the tree alone misses the right page.
