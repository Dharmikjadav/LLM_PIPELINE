# liteparse_engine

Python subprocess wrapper around the **LiteParse** Node.js CLI
(github.com/run-llama/liteparse). Calls `lit parse` once per PDF,
caches the per-page JSON keyed by file signature, and exposes a
normalised `LiteParsePage` shape that the rest of the pipeline
consumes.

## Why this module exists

`LiteParse` produces high-quality layout + table + caption extraction
in a single fast pass — exactly the structured output we'd otherwise
synthesise from PyMuPDF + pdfplumber + camelot. Using it as a primary
source lets us:

- Get better table reconstruction (LiteParse handles borderless +
  multi-line cells natively).
- Get cleaner text bboxes that respect multi-column reading order.
- Reduce vision-model usage by extracting chart labels / legend
  text *before* sending the chart to Ollama (see `vision_engine/vision_gate.py`).

The wrapper is **opt-in** via `--use-liteparse` at the pipeline level.
When the `lit` binary isn't installed, every code path that touches
this module degrades to a clear `ImportError` with an install hint,
and `run_pipeline.py` falls through to the existing detectors.

## Install

System dependency: **Node.js** (any LTS).

The package is **scoped** under `@llamaindex` on npm — note the
``@llamaindex/`` prefix. The bare name ``liteparse`` returns 404.
Both ``lit`` and ``liteparse`` are valid CLI names after install.

```bash
npm install -g @llamaindex/liteparse        # installs the `lit` CLI globally
lit --version                                # confirm
```

Or, with a vendored copy in your `node_modules`:

```bash
npm install @llamaindex/liteparse
export LITEPARSE_BIN="$(pwd)/node_modules/.bin/lit"
```

### Windows + PowerShell notes

- The MSI from nodejs.org updates the **system** PATH but only for
  **new** shell sessions. Close and reopen PowerShell after install.
- npm's global bin dir on Windows (typically
  ``%APPDATA%\npm\``) is NOT always on the default user PATH. Either:
  - **Set `LITEPARSE_BIN`** to the absolute path:
    ``[Environment]::SetEnvironmentVariable("LITEPARSE_BIN",
    "$env:APPDATA\npm\lit.cmd", "User")``
  - **Add `%APPDATA%\npm` to user PATH**:
    ``$u = [Environment]::GetEnvironmentVariable("Path", "User"); ``
    ``[Environment]::SetEnvironmentVariable("Path", "$u;$env:APPDATA\npm", "User")``
- PowerShell's default execution policy blocks ``.ps1`` scripts; the
  ``.cmd`` shim works either way, but bare ``lit`` / ``npm`` in a
  PowerShell window may fail until you run
  ``Set-ExecutionPolicy -Scope CurrentUser RemoteSigned``.

Check the binary from Python:

```bash
python -m liteparse_engine.run_engine --check-binary
```

## CLI

```bash
# Parse a PDF, write per-page JSON to liteparse_engine/output/cache/<sig>/
python -m liteparse_engine.run_engine --pdf input.pdf --verbose

# Same, but pinned output dir
python -m liteparse_engine.run_engine --pdf input.pdf --output liteparse_engine/output

# Subset of pages
python -m liteparse_engine.run_engine --pdf input.pdf --pages 1,2,5

# Just probe the binary
python -m liteparse_engine.run_engine --check-binary
```

The cache key is `(absolute_path, size, mtime)`. A second run on the
unchanged PDF returns instantly without spawning Node.

## Python API

```python
from liteparse_engine import is_available, run_liteparse, parse_result

if not is_available():
    raise RuntimeError("install lit first: npm install -g liteparse")

result = run_liteparse("input.pdf", output_dir="liteparse_engine/output")
if not result.ok():
    print("liteparse failed:", result.status, result.error)
else:
    pages = parse_result(result)               # dict[int, LiteParsePage]
    for page_num, page in pages.items():
        print(page_num, len(page.blocks), len(page.tables), len(page.figures))
```

## Output shape

Per-page `LiteParsePage` (see `models.py`):

```python
LiteParsePage(
    page=22,
    page_size=[595.28, 841.89],
    blocks=[
        LiteParseBlock(kind="heading", bbox=[55, 70, 540, 90],
                       text="Consolidated P&L", confidence=0.98),
        LiteParseBlock(kind="text",    bbox=[55, 100, 290, 410],
                       text="Revenue grew strongly...", confidence=0.95),
    ],
    tables=[
        LiteParseTable(
            bbox=[310, 100, 540, 400],
            title="Revenue by region",
            headers=["Region", "FY23", "FY24"],
            rows=[["Asia", "100", "120"]],
            rows_keyed=[{"Region": "Asia", "FY23": "100", "FY24": "120"}],
            confidence=0.94,
        ),
    ],
    figures=[ ... ],
    avg_confidence=0.96,
)
```

This shape feeds:

- `region_router.LiteParseLayoutDetector` (each block becomes a `Region`).
- `region_router.LiteParseTableProvider` / `LiteParseTextProvider`
  (fill region content directly from `LiteParsePage`).
- `vision_engine.vision_gate.should_call_vision()` (uses
  `avg_confidence` + `has_visual_content()` to skip vision on pages
  LiteParse already covered).

## Schema-drift tolerance

LiteParse's JSON has evolved across minor versions. The parser tries
multiple field-name candidates in order:

| Concept | Field names tried (in order) |
|---------|------------------------------|
| Blocks  | `blocks`, `items`, `elements`, `regions`, `content` |
| Tables  | `tables`, `structured_tables` |
| Figures | `figures`, `images`, `pictures` |
| bbox    | `bbox`, `box`, `rect`, `bounding_box` |
| Text    | `text`, `content`, `value`, `raw_text` |
| Kind    | `kind`, `type`, `category`, `label` |
| Page #  | `page`, `page_number`, `pageNum`, `page_no`, `index` |

Unknown fields land in `extras`, not lost.

If a future version changes things wildly, only `parser.py` needs
updating — everything downstream consumes `LiteParsePage`.

## Failure modes

| Status | Cause | Caller behaviour |
|--------|-------|------------------|
| `ok` | All pages parsed | Use the result |
| `binary_missing` | `lit` not on PATH | Fall back to heuristic detector |
| `timeout` | Wall-clock budget exceeded | Fall back |
| `exit_code` | `lit parse` returned non-zero | Fall back; log stderr |
| `parse_error` | Subprocess crashed or output unreadable | Fall back |

Every path returns a `LiteParseResult` — the wrapper never raises into
the calling pipeline.

## Performance notes

- Cold start: ~200 ms (node + lit). Negligible vs. minute-scale indexing.
- Per-page cost: depends on LiteParse version; rule of thumb 0.5–2 s/page
  for native-text PDFs, 4–8 s/page when `--ocr` fallback kicks in.
- Memory: peaks around 300–500 MB for typical financial PDFs.
- Concurrency: one subprocess per PDF. `LITEPARSE_MAX_CONCURRENT`
  env var allows running multiple PDFs in parallel from `run_engine.py`.

## Offline compliance

LiteParse the binary runs entirely locally (Node.js + Sharp/libvips
ship as prebuilt binaries). The wrapper activates the project's
offline guard on import so any HF-cached optional model loaders stay
offline.

### OCR fallback is OFF by default (intentional)

The default `DEFAULT_LIT_FLAGS` does **NOT** include `--ocr`. Reason:
when `lit` runs with `--ocr`, it falls back to tesseract.js for
image-only pages, and **tesseract.js has a hardcoded CDN fetch for
language-data files** at `cdn.jsdelivr.net` when `TESSDATA_PREFIX`
isn't set. That fetch fails in air-gapped deployments and is the
exact failure mode this project is built to avoid.

PaddleOCR (via `pdf_parser/extractors/ocr_router.py`) already covers
scanned pages with local model weights. LiteParse's tesseract.js
path is both redundant AND a network-attack surface, so we drop it.

If you DO need LiteParse's OCR path (e.g. you've measured that
PaddleOCR + the existing borderless reconstruction misses
something), opt in **explicitly**:

```bash
# Bundle eng.traineddata locally first:
#   mkdir -p tessdata && curl -L \
#     https://github.com/tesseract-ocr/tessdata_best/raw/main/eng.traineddata \
#     -o tessdata/eng.traineddata
# (do this once on a machine with internet, then ship the dir.)

# Then in the air-gapped env:
set TESSDATA_PREFIX=C:\path\to\tessdata
set LITEPARSE_ENABLE_OCR=1
```

The runner refuses to add `--ocr` unless **both** env vars are set —
setting `LITEPARSE_ENABLE_OCR=1` alone produces a clear warning and
falls back to the no-OCR default.

## Caveats

- LiteParse is JavaScript — Python error handling can't recover from
  certain native crashes (e.g. Sharp / libvips memory blow-up). The
  wrapper catches the subprocess exit and reports it; if it happens
  repeatedly on a specific PDF, drop `--use-liteparse` for that file.
- LiteParse's bbox coordinate system is top-left-origin in PDF
  points, matching PyMuPDF. No conversion needed.
- Cache files live forever by default. `lib/session_cleanup.py` wipes
  them when a FastAPI session ends; for standalone CLI use, prune
  `liteparse_engine/output/cache/` manually.
