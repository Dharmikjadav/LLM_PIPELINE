# PageIndex Vectorless RAG

A fully-local, vectorless RAG system for long PDFs. Builds a hierarchical
**Table-of-Contents tree** of a document, then uses a local Ollama LLM to
**reason over the tree** instead of doing similarity search over chunks.

No vector DB. No chunking. No cloud APIs. Citations to specific pages, tables,
and charts.

```
PDF                              query
 │                                 │
 ▼                                 ▼
parse + OCR + tables + charts   query_engine (intent + keywords)
 │                                 │
 ▼                                 ▼
hierarchy + tree_index         tree_search + page_scanner (keyword fallback)
 │                                 │
 ▼                                 ▼
output/unified/page_NNN.json    qa_engine (evidence assembly + LLM)
                                   │
                                   ▼
                                Final Answer + Sources + Confidence
```

---

## Quick start (5 minutes)

```bat
:: 1. Install Python deps
pip install -r pdf_parser/requirements.txt
pip install -r table_engine/requirements.txt
pip install -r vision_engine/requirements.txt
pip install -r qa_engine/requirements.txt
pip install -r pageindex_core/requirements.txt

:: 2. Pull Ollama models (one command — covers text + vision)
python setup_ollama.py

:: 3. Verify everything is ready
python doctor.py

:: 4. Index a PDF (auto-detects TOC, extracts text/tables/charts)
python run_pipeline.py --pdf_path your_doc.pdf --fast-tree --vision-model moondream --verbose

:: 5. Ask questions
python query.py --query "What was Q4 revenue?" --model qwen2.5:3b
```

`doctor.py` will tell you exactly what's missing if any step fails.

---

## Hardware tiers — pick the right models for your machine

| Tier | RAM needed | Models | Speed | Quality | Recommended for |
|---|---|---|---|---|---|
| **Minimal** | 8 GB | `llama3.2` (text) + `moondream` (vision) | ⚡⚡⚡ Fast | Decent | Older laptops, quick demos |
| **Balanced** *(recommended)* | 12 GB | `llama3.2` + `moondream` + `qwen2.5:3b` (QA) | ⚡⚡ | Good | Most users |
| **Full** | 24 GB+ | `llama3.2` + `qwen3.5:9b` + `llava` + `moondream` | ⚡ | Best | Workstations, GPU |

Pull the tier you want:

```bat
python setup_ollama.py --tier minimal     :: ~3.7 GB
python setup_ollama.py --tier balanced    :: ~6.7 GB  (recommended)
python setup_ollama.py --tier full        :: ~15 GB
```

Or let `setup_ollama.py` auto-pick based on your hardware:

```bat
python setup_ollama.py             :: prompts you with the auto-detected tier
python setup_ollama.py --auto      :: skips the prompt and uses the recommendation
```

The detector reads RAM via `psutil` and GPU VRAM via `nvidia-smi` and picks
`full` if you have a 12 GB+ GPU or 24 GB+ RAM, `balanced` if you have 12 GB+ RAM,
otherwise `minimal`.

### Why these models

- **`llama3.2` (2 GB)** — fast text reasoning for tree building / hierarchy detection.
- **`qwen2.5:3b` or `qwen3.5:9b`** — better instruction following + cleaner JSON for QA. Use these for `query.py --model`.
- **`moondream` (1.7 GB)** — tiny but capable VLM. ~4× faster than llava on CPU. Use for chart extraction unless you have a GPU.
- **`llava` (4.7 GB)** — higher-quality chart reading. Slower on CPU. Use if you have ≥16 GB RAM and patience.

---

## Two top-level commands

### `run_pipeline.py` — index a PDF

```bat
python run_pipeline.py --pdf_path doc.pdf --fast-tree --vision-model moondream --verbose
```

Six stages (each writes to a known directory):

1. `pdf_parser` → `output/json/page_NNN.json` (text + OCR + basic tables + images)
2. `table_engine` → `table_engine/output/json/tbl_pNNN_*.json` (camelot + pdfplumber + OCR)
3. `hierarchy_detector` or `pageindex_core` → tree-of-contents
4. `tree_index` → `tree_index/output/tree_index.json`
5. `vision_engine` → `vision_engine/output/json/img_pNNN_render.json` (charts via llava/moondream)
6. `pipeline.page_merger` → `output/unified/page_NNN.json` (merged per-page view)

#### Speed escape hatches

| Flag | What it does |
|---|---|
| `--fast-tree` | Skip per-node summaries, cap TOC scan at 10 pages |
| `--no-vision` | Skip the vision pass entirely (biggest single speedup) |
| `--vision-model moondream` | 4× faster than llava |
| `--vision-timeout 600` | Bump per-page timeout (default: 300 s for llava, 180 s for moondream) |
| `--vision-pages 22,23` | Only render specific pages |
| `--no-merge` | Skip the unified output stage |
| `--tree-builder headings` | Skip pageindex_core (TOC-first), use legacy heading-based path |

### `query.py` — answer a question

```bat
python query.py --query "Give me COVID-19 Response" --model qwen2.5:3b --verbose
```

Three stages:
1. `query_engine` — extract intent, keywords, entities, synonyms
2. `tree_search` + **`page_scanner`** keyword fallback — find relevant pages
3. `qa_engine` — assemble evidence, run LLM with strict prompt, return cited bullet answer

Output format:

```
Final Answer:
* Sun Pharma's COVID-19 response was a multi-pronged approach...
* Maintained manufacturing continuity globally
* Focus on safety and well-being of all employees

Source:
* Page 8 (Text)

Confidence:
0.78
```

If the answer truly isn't in the document, you get exactly:

```
Final Answer: Not found in document.
```

---

## Performance — `--fast-index` for low-resource hardware

Indexing a 290-page PDF on a **16 GB / 4-core / no-GPU** laptop without
optimisation takes 3–4 hours: every page goes through every extractor.
The fast-index path classifies pages once with a tiny fitz pre-pass,
then the heavy extractors only run where they're needed.

### One-flag fast mode

```bat
python run_pipeline.py --pdf_path your.pdf --fast-index --verbose
```

`--fast-index` enables:
- the page classifier (text / scanned / table / chart / mixed)
- table_engine only on classified `table` pages (often ~30, not 290)
- vision_engine only on classified `chart`/`mixed` pages (often ~40)
- moondream as the vision model
- heading-based tree builder + no per-node summaries
- `--toc-check-pages 10`

Estimated wallclock for the 290-page report:

| Stage | Without `--fast-index` | With `--fast-index` |
|---|---|---|
| pdf_parser | ~10 min | ~4 min |
| table_engine | ~35 min on 290 pages | ~7 min on ~30 pages |
| hierarchy + tree | ~3 min | ~3 min |
| vision (moondream) | ~150 min on 290 pages | ~20 min on ~40 chart pages |
| merge | ~2 min | ~2 min |
| **total** | **~3.5 h** | **~36 min** |

### Resume after a failure: `--from-cache`

Each finished stage drops a `_done_<stage>.json` marker pinned to the
PDF's size + mtime. Re-running with `--from-cache` skips any stage whose
output already matches:

```bat
python run_pipeline.py --pdf_path your.pdf --fast-index --from-cache --verbose
```

If you edit the PDF or replace it, the markers automatically invalidate.

### Disable the classifier (rarely needed)

```bat
python run_pipeline.py --pdf_path your.pdf --no-classify ...
```

Useful only if a particular PDF confuses the heuristics. The classifier
is intentionally **conservative** — when a page is ambiguous it falls
through to "mixed" so downstream extractors still run.

### Inspect classification output

```bat
python -c "from pdf_parser.page_classifier import load_classification, summarize_classification; ^
           cls = load_classification('output'); ^
           print(summarize_classification(list(cls.values())) if cls else 'no classification')"
```

The classification is also embedded in each `output/json/page_NNN.json`
under `metadata.classification`.

---

## Inspecting a built tree

`tree_inspect.py` prints, filters, or interactively walks the
`tree_index/output/tree_index.json` produced by `run_pipeline.py`.

```bat
python tree_inspect.py --stats               :: just the headline numbers
python tree_inspect.py --depth 2             :: top 2 levels of the tree
python tree_inspect.py --grep "covid"        :: filter nodes by title/summary
python tree_inspect.py --node 0042           :: detailed view of one node
python tree_inspect.py --interactive         :: walk the tree by node_id

python tree_inspect.py --tree some/other/tree.json   :: any tree path
```

`--stats` example output:

```
Tree statistics
  Total pages  298
  Node count   175
  Max depth    4
  Pages cover  295 / 298 (99%)
  With summary 164
  With tables  22
```

---

## Shared `OllamaClient` ([lib/ollama_client.py](lib/ollama_client.py))

A single class consolidates the common HTTP plumbing (chat, stream, vision
base64, retries, health checks) used by every module that talks to Ollama.
New code should import it directly:

```python
from lib.ollama_client import OllamaClient

client = OllamaClient()                       # uses 127.0.0.1:11434 by default
if not client.health_check():
    raise RuntimeError("Ollama not running")

reply = client.generate(
    system="You are a helpful assistant.",
    user="Summarise this paragraph in 1 sentence: ...",
    model="qwen2.5:3b",
)

for chunk in client.stream_chat(
    [{"role": "user", "content": "tell me a story"}],
    model="llama3.2",
):
    print(chunk, end="", flush=True)

# Vision
caption = client.chat(
    [{"role": "user", "content": "What's in this image?"}],
    vision=True,
    image_paths=["chart.png"],
)
```

The existing per-module clients (`qa_engine/llm/ollama_client.py`,
`vision_engine/vision/ollama_vision.py`, etc.) still work — they can be
migrated incrementally to delegate to this shared client.

---

## Tests

The test suite is in `tests/` and uses **mocked Ollama responses** — no real
server, no internet. Runs in well under a second.

```bat
pip install pytest
python -m pytest tests/ -v
```

20 tests cover:
- `lib/ollama_client.py` — health check, model list, chat, vision base64, JSON-mode passthrough, retry on 5xx, default loopback IP
- The three migrated modules (`query_engine.parser`, `tree_index.summarizer`,
  `hierarchy_detector.llm_analyzer`) — confirms each delegates to the shared
  client and that `is_available()` results are cached after the first hit

To add a test, drop a `test_*.py` in `tests/` and use the fixtures defined in
[tests/conftest.py](tests/conftest.py): `fake_tags_response`,
`fake_chat_response`, `fake_chat_json_response`, `patched_requests`.

---

## Per-module CLIs (for debugging a single stage)

Each subsystem has its own runner — useful when you don't want to re-run all 6 stages:

```bat
python -m pdf_parser.run_parser       --pdf doc.pdf --output output
python -m table_engine.run_engine     --pdf doc.pdf
python -m hierarchy_detector.run_detector --input output/json/all_pages.json
python -m tree_index.run_indexer      --hierarchy hierarchy_detector/output/hierarchy.json
python -m vision_engine.run_engine    --pdf doc.pdf --render --pages 22 --model llava
python -m query_engine.run_engine     --query "..."
python -m tree_search.run_searcher    --tree tree_index/output/tree_index.json --query "..."
python -m qa_engine.run_qa            --query "..." --tree tree_index/output/tree_index.json --pages-dir output
```

---

## Offline guarantees

After the one-time setup (pulling models + Python packages), the entire
runtime is **fully offline**. Specifically:

- All LLM calls go to `http://127.0.0.1:11434` (Ollama).
- `litellm` telemetry is disabled (`LITELLM_DISABLE_TELEMETRY=True`).
- HuggingFace tokenizer downloads are blocked (`HF_HUB_OFFLINE=1`).
- PaddleOCR uses cached models from `~/.paddlex/`.
- No analytics, no auto-update checks, no phone-home.

You can prove it by disconnecting your network and running:

```bat
python run_pipeline.py --pdf_path doc.pdf --fast-tree --no-vision --verbose
```

---

## Troubleshooting

### "Ollama not reachable"
```bat
ollama serve            :: in a separate terminal
python doctor.py        :: re-verify
```

### "Failed to extract JSON" during tree build
Your text model is too small. Switch to `qwen3.5:9b`:
```bat
python run_pipeline.py --pdf_path doc.pdf --text-model qwen3.5:9b --fast-tree --verbose
```
Or skip the TOC-first path:
```bat
python run_pipeline.py --pdf_path doc.pdf --tree-builder headings --fast-tree --verbose
```

### "Ollama timed out" on vision
Switch to `moondream` (4× faster) or raise the timeout:
```bat
python run_pipeline.py --pdf_path doc.pdf --vision-model moondream --verbose
:: or
python run_pipeline.py --pdf_path doc.pdf --vision-model llava --vision-timeout 900 --verbose
```

### Wrong page retrieved → "Not found in document"
The keyword scanner usually fixes this. Run with `--verbose` and look for
`[page_scanner] added N keyword page(s)` in the output. If it's missing your
intended terms, add synonyms to `query_engine/entity_extractor.py::_SYNONYMS`.

### OCR errors (`paddlepaddle 3.x` runtime bug)
Known Windows issue. OCR failures are non-fatal — pipeline still runs. To
work around, downgrade:
```bat
pip install "paddlepaddle==3.0.0" --force-reinstall
```

---

## Project layout

```
.
├── doctor.py                    # python doctor.py — pre-flight check
├── setup_ollama.py              # python setup_ollama.py — pull models (auto-tier)
├── tree_inspect.py              # python tree_inspect.py — print / browse the tree
├── run_pipeline.py              # 6-stage indexing pipeline
├── query.py                     # answer a question
│
├── lib/
│   └── ollama_client.py         # shared Ollama HTTP client (new code uses this)
│
├── tests/                       # pytest, mocked Ollama (no server needed)
│   ├── conftest.py
│   ├── test_ollama_client.py
│   └── test_migrated_modules.py
│
├── pdf_parser/                  # text + OCR (PaddleOCR) + basic tables + images
├── table_engine/                # camelot + pdfplumber + OCR table extraction
├── hierarchy_detector/          # heading-based hierarchy (legacy path)
├── pageindex_core/              # TOC-first tree builder (ported from VectifyAI/PageIndex)
├── tree_index/                  # tree_index.json builder (consumes either path)
├── vision_engine/               # llava/moondream chart extraction
├── query_engine/                # query intent + keyword extraction
├── tree_search/                 # tree retrieval + page_scanner keyword fallback
├── qa_engine/                   # evidence assembly + LLM answer
├── pipeline/                    # page_merger (unified output)
│
├── output/                      # pdf_parser output (page JSONs) + unified/
├── tree_index/output/           # tree_index.json
├── table_engine/output/         # extracted tables
├── vision_engine/output/        # chart analyses
└── hierarchy_detector/output/   # hierarchy.json
```

See [CLAUDE.md](CLAUDE.md) for a deeper architectural walkthrough — the DAG of
on-disk artefacts, prompt sentinels, and module contracts.

---

## Acknowledgements

- The TOC-first builder (`pageindex_core/`) is a port of
  [VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex) (MIT) adapted
  to run on local Ollama via litellm.
- Tree retrieval scoring + multi-hop reasoning extend that approach with a
  deterministic page-text keyword fallback for cases where the tree
  alone misses the right page.
