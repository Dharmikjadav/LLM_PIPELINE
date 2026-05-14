# region_router

Enterprise layout-detection + region-routing layer for the PageIndex
pipeline. Sits between the existing per-page extractors and the
hierarchical PageIndex / QA stages.

## Architecture

```
PDF
 ↓  PyMuPDF / pdfium rendering
 ↓  Page Classification               (pdf_parser/page_classifier.py)
 ↓  Layout Detection                  (region_router/detectors.py)
 ↓  Region Routing                    (region_router/router.py)
 │
 ├── Text Regions       → TextProvider / OCRTextProvider (PaddleOCR)
 ├── Bordered Tables    → BorderedTableProvider  (camelot / pdfplumber)
 ├── Borderless Tables  → BorderlessTableProvider (column-edge voting)
 ├── Charts / Diagrams  → ChartProvider          (qwen2.5-vl via Ollama)
 └── Complex Regions    → MinerUProvider         (heavy fallback)
                          ↑ also escalates from any failing provider
 ↓  Structured JSON                   (<output>/regions/page_NNN.json)
 ↓  Hierarchical PageIndex            (tree_index/)
 ↓  Metadata Retrieval                (query.py)
 ↓  Ollama QA                         (qa_engine/)
```

## Constraints

- **NO vector databases.**
- **NO OCR text flattening.** Every region keeps its lines and (when
  available) words with bounding boxes.
- **Layout hierarchy preserved.** Regions → lines → words; columns
  + reading order assigned per-page.
- **Coordinates preserved** at every level — bbox is mandatory on
  regions and lines, optional but populated on words.
- **Fully offline.** No cloud API calls; every model is local.

## Output shape (per page)

```json
{
  "page_number": 22,
  "page_size":   [595.28, 841.89],
  "layout_detector": "heuristic",
  "column_count": 2,
  "elapsed_sec":  0.4123,
  "fallback_used": false,
  "regions": [
    {
      "region_id": "p022_r00",
      "page_number": 22,
      "region_type": "text",
      "bbox": [55.2, 70.1, 290.0, 410.5],
      "reading_order": 0,
      "column": 0,
      "provider": "pdfplumber_native",
      "extraction_status": "extracted",
      "content": {
        "lines": [
          {
            "bbox": [55.2, 70.1, 280.4, 82.0],
            "text": "Consolidated Results — FY24",
            "words": [
              {"bbox": [55.2, 70.1, 158.6, 82.0], "text": "Consolidated"},
              {"bbox": [162.1, 70.1, 230.7, 82.0], "text": "Results"},
              ...
            ]
          },
          ...
        ],
        "char_count": 2841
      }
    },
    {
      "region_id": "p022_r01",
      "region_type": "table_borderless",
      "bbox": [310.0, 70.1, 540.0, 420.5],
      "reading_order": 1,
      "column": 1,
      "provider": "borderless_cluster",
      "extraction_status": "extracted",
      "content": { /* full ExtractedTable.to_dict() */ }
    },
    ...
  ]
}
```

## Default configuration (no extra deps)

```python
from region_router import build_default_router

router = build_default_router(
    output_dir="output",
    pages_dir="output",                 # pdf_parser output
    tables_dir="table_engine/output",
    vision_dir="vision_engine/output",
)
router.process_pdf("input.pdf")
```

Or from the command line:

```bat
python -m region_router.run_router ^
    --pdf input.pdf ^
    --output output ^
    --tables-dir table_engine/output ^
    --vision-dir vision_engine/output ^
    --verbose
```

## Best-tools mapping (enterprise spec)

| Stage                       | Tool                                | Status            |
| --------------------------- | ----------------------------------- | ----------------- |
| PDF rendering               | PyMuPDF (default), pdfium (optional)| ✅ both wired     |
| OCR (primary)               | PaddleOCR                           | ✅ used by OCRTextProvider |
| OCR (fallback)              | SuryaOCR                            | ✅ used by pdf_parser/ocr_router |
| Layout detection            | DocLayout-YOLO                      | ✅ wired (lazy import) |
| Layout detection (optional) | PP-StructureV3                      | ✅ wired (V2 fallback) |
| Layout detection (optional) | LayoutParser, Surya Layout          | ⬜ not wired (detectron2/surya deps) |
| Table extraction            | PP-StructureV3, Microsoft TATR      | ✅ both wired     |
| Reading order               | Docling                             | ✅ wired (provider) |
| Complex fallback            | MinerU                              | ✅ wired (post-0.7 + pre-0.7 dispatch) |
| Markdown reconstruction     | Marker                              | ✅ wired (new provider) |
| Vision model                | qwen2.5vl:7b                        | ✅ project default |
| QA model                    | qwen2.5:14b                         | ✅ project default |

## Plugging in heavier components

### 1. PP-Structure (PaddleOCR layout)

```bat
pip install "paddleocr[layout]"
:: V3 API auto-detected; V2 used as fallback
```

```python
from region_router import RegionRouter, PPStructureLayoutDetector
router.detector = PPStructureLayoutDetector(lang="en", use_gpu=True)
```

Status: **wired**. Auto-detects PPStructureV3 (paddleocr ≥ 3.0) and falls
back to PPStructure (paddleocr 2.x). Region labels (Text/Title/List/
Table/Figure/...) map to RegionType internally. Bboxes are
rescaled from rendered-pixel to PDF-point space.

### 2. DocLayout-YOLO

The PRIMARY layout detector in the architecture spec.

```bat
pip install doclayout-yolo huggingface-hub
```

```python
from region_router import DocLayoutYOLODetector
router.detector = DocLayoutYOLODetector(device="cuda")
```

Status: **wired**. Weights auto-download from
`juliozhao/DocLayout-YOLO-DocStructBench` on first call. Class IDs 0–9
(title / text / abandon / figure / figure_caption / table /
table_caption / table_footnote / formula / formula_caption) are
mapped to the corresponding RegionType.

### 3. Table Transformer (Microsoft TATR)

```bat
pip install transformers torch torchvision pillow
```

```python
from region_router import RegionRouter, RegionType, TableTransformerProvider
router.providers[RegionType.TABLE_BORDERED]   = TableTransformerProvider()
router.providers[RegionType.TABLE_BORDERLESS] = TableTransformerProvider()
```

The provider does:
1. Render the region crop at 200 DPI.
2. Run `microsoft/table-transformer-structure-recognition-v1.1-all`.
3. Reconstruct the cell grid by intersecting row × column boxes.
4. OCR each cell with PaddleOCR via the shared `OCRTextProvider`.
5. Emit `content = {cells: [{row, col, bbox, text, confidence}],
   n_rows, n_cols, headers, rows}`.

Status: **wired**.

### 4. MinerU (full-document heavy fallback)

```bat
pip install magic-pdf[full]
magic-pdf --help    :: one-time: download model weights (~3 GB)
```

```python
from region_router import RegionRouter, MinerUProvider
router.complex_provider = MinerUProvider(device="cuda")
```

Status: **wired**. Tries the post-0.7 `data.dataset` /
`doc_analyze_by_custom_model` API first, falls back to the pre-0.7
`UNIPipe` API. Region content includes `markdown` + structured
`blocks`. Automatically invoked by `RegionRouter` when:

- A region is classified as `RegionType.COMPLEX` by the layout
  detector.
- A primary provider sets `extraction_status = "failed"` and a
  `complex_provider` is configured.

### 5. Marker (markdown reconstruction)

```bat
pip install marker-pdf
```

```python
from region_router import RegionRouter, RegionType, MarkerMarkdownProvider
router.providers[RegionType.TEXT]    = MarkerMarkdownProvider()
router.providers[RegionType.COMPLEX] = MarkerMarkdownProvider()
```

Status: **wired**. Strong on multi-column scientific layouts,
equations, and references. Output:
`content = {markdown, metadata, extraction_method: "marker"}`.

### 6. Docling (reading order + structured conversion)

```bat
pip install docling
```

```python
from region_router import RegionRouter, RegionType, DoclingProvider
router.providers[RegionType.TEXT] = DoclingProvider()
```

Status: **wired**. Exports markdown + DocTags items with bboxes.
Useful as an alternate to the heuristic column-cluster + y-sort
reading-order strategy. Output:
`content = {markdown, doctags, extraction_method: "docling"}`.

### 7. pdfium renderer

```bat
pip install pypdfium2
```

```python
from region_router import render_page_to_path, available_backends
print(available_backends())   # ['pymupdf', 'pdfium']

png_path = render_page_to_path("input.pdf", 22, dpi=300, backend="pdfium")
```

Status: **wired** in `region_router/renderers.py`. Use this when a
specific PDF's MuPDF rasterisation differs from Chrome's PDF view
(rare; mostly CJK / scanned-PDF edge cases).

## Models

The pipeline's enterprise model defaults follow the architecture spec:

| Role                | Default          | Alternates           |
| ------------------- | ---------------- | -------------------- |
| Vision (charts only)| qwen2.5vl:7b     | qwen2.5vl:3b, moondream |
| QA / reasoning      | qwen2.5:14b      | gemma3:12b, mistral-small, qwen3:8b |
| Tree summarisation  | qwen2.5:3b       | llama3.2             |

`doctor.py` checks every default; `qa_engine/config.py` and
`vision_engine/config.py` set the canonical values.

**NOT used:**
- 32B+ VLMs — no useful return on the speed cost.
- Vision models as primary OCR — PaddleOCR (with SuryaOCR fallback)
  owns the OCR path; vision is reserved for charts / diagrams /
  figures.

## Offline compliance after marker-pdf / magic-pdf install

`pip install marker-pdf` and `pip install magic-pdf[full]` transitively
install cloud LLM/storage SDKs (`openai`, `anthropic`, `google-genai`,
`boto3`, `azure-openai`) that the libraries CAN use as optional
fallbacks but do NOT use by default.

`lib/offline_guard.py::activate_offline_mode()` neutralises them by:

- Setting each provider's API key to `OFFLINE-DISARMED`.
- Pointing each provider's base URL at `http://127.0.0.1:1/` (a
  guaranteed-dead loopback port).
- Disabling AWS IMDS metadata lookups.
- Forcing `MARKER_USE_LLM=false`.

These are HARD overrides (not `setdefault`) — operator-supplied keys
in the parent shell or `~/.aws/credentials` are deliberately stomped
on. The opt-out is `PAGEINDEX_OFFLINE_DISARM_CLOUD=0`.

Verify the disarm with:

```bat
python doctor.py --offline-audit
```

You should see all 5 installed cloud SDKs flagged `[!]` with
`installed (disarmed)` and the bottom line:
```
Cloud-SDK disarm state:
  Disarm active: YES
  Sentinel keys set: 20/20
```

## Pip dependency-conflict notes

After installing marker-pdf + magic-pdf, pip prints "ERROR: pip's
dependency resolver" warnings about:

| Conflict | Reality |
|---|---|
| `litellm requires click==8.1.8` (have 8.3.3) | minor; not exercised |
| `litellm requires openai==2.24.0` (have 1.109.1) | litellm in this project uses the `ollama/` adapter — OpenAI client path is never reached |
| `litellm requires pydantic==2.12.5` (have 2.10.6) | minor 2.x compatibility |
| `pdfplumber requires pdfminer.six==20251230` (have 20250506) | minor; pdfplumber works with both |

The 16-import smoke test (`_smoke_offline.py`) confirms all 16 entry
points still import cleanly after the downgrade. The warnings are
cosmetic for this project's code paths.

If a runtime error surfaces (e.g. `pageindex_core` TOC builder
breaking on openai 1.x APIs), the recovery is:

```bat
:: Pin litellm to a release that accepts the current openai/pydantic.
pip install --upgrade litellm

:: Or, if marker-pdf's openai==1.109.1 cap blocks the upgrade:
pip install "openai>=1.65.2,<2"  "litellm<1.80"
```

## Pipeline integration

`run_pipeline.py` exposes `--use-region-router` (off by default). When
set, the router runs AFTER `pdf_parser`, `table_engine`, and
`vision_engine` have produced their respective outputs, so the
heuristic detector can synthesize regions from disk. The existing
PageIndex tree build and QA paths are unchanged — the region JSONs are
purely additive, ready for downstream consumers that want richer
per-region content.

## Why "additive"?

The current pipeline already does most of the work (text extraction,
table extraction, vision analysis). The router's contribution is:

1. **Unification.** A single per-page JSON with all regions in one
   place, typed consistently, with stable IDs.
2. **Reading order + columns.** The router clusters x-centroids and
   sorts top-to-bottom inside each column, so prose reconstruction is
   deterministic.
3. **Region-level provenance.** Every region carries `detector`,
   `provider`, `extraction_status`. Operators can grep
   `extraction_status: "failed"` across the corpus and see exactly
   where degradation happened.
4. **Plug-in surface.** Heavier components (PP-Structure, TATR,
   DocLayout-YOLO, MinerU) plug in at well-defined interfaces. No
   architectural surgery to add them later.

## Failure semantics

Each region has `extraction_status ∈ {pending, extracted, failed, skipped}`:

- `pending` — never seen by a provider (router malfunction; should
  not occur).
- `extracted` — `content` is filled with structured data.
- `failed` — provider raised an exception; `extras.error` carries the
  message. If `complex_provider` is configured, the router escalates
  to it before declaring final failure.
- `skipped` — no provider registered for this region type, or the
  provider deliberately declined (e.g. ChartProvider with no
  vision_dir).

Provider failures never crash the pipeline. The page JSON is written
either way, with per-region status flags.
