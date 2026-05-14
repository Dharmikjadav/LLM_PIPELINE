# borderless_engine

Coordinate-aware borderless-table reconstruction.

Built for PDFs whose tables have **no vertical lines, no separators,
whitespace-separated columns, multi-line cells, and uneven
alignment** — exactly the cases where OCR text flattening destroys
the structure.

## Constraints honoured

| Constraint | How |
|---|---|
| **NO spaces / tabs / plain-text parsing** | The pipeline reads only bbox coordinates from pdfplumber's `extract_words()` (native) or PaddleOCR's polygon output (scanned). Text content is used only at the end for header detection and the numeric-density gate. |
| **NO OCR reading order** | The pipeline re-derives row order from y-midline clustering, NOT from the order in which OCR emits lines. |
| **USE bbox coordinates** | Every clustering decision is geometric. |
| **USE x-axis clustering** | `detect_column_edges` votes on word-left-x positions; ≥3 distinct rows must agree for an edge to survive. |
| **USE y-axis clustering** | `cluster_rows` groups words whose y-midlines fall within 2.5 pt of each other. |
| **USE row grouping** | Visual rows → logical rows via the multi-line merge step. |
| **USE column grouping** | Words are slotted into the nearest column edge ≤ their x0. |

## 6-step pipeline

```
   PDF
    │
    ▼  Step 1: detect table region      (DocLayout-YOLO / PP-StructureV3 / explicit bbox)
    │
    ▼  Step 2: detect text boxes        (pdfplumber for digital; PaddleOCR polygons for scanned)
    │
    ▼  Step 3: word-level OCR           (only on scanned regions; native words pass through)
    │
    ▼  Step 4: row clustering           (y-midline grouping; tol = 2.5 pt)
    │
    ▼  Step 5: column clustering        (x-start voting; ≥3 rows must agree)
    │
    ▼  Step 6: structured reconstruction
    │            - assign words to (row, col)
    │            - merge multi-line cells (label-column-empty heuristic)
    │            - detect header rows
    │            - emit canonical JSON
    ▼
    BorderlessTable -> canonical JSON
```

## Canonical output (matches the spec)

```json
{
  "type":       "table",
  "headers":    ["Description", "Quantity", "Amount"],
  "rows": [
    ["Net Revenue",       "100", "1,234.5"],
    ["Cost of Goods Sold", "85",  "(800.0)"],
    ["Gross Profit",       "15",  "434.5"]
  ],
  "bbox":       [55.2, 90.0, 540.0, 640.5],
  "confidence": 0.86,
  "page":       4
}
```

The diagnostic view (`BorderlessTable.to_dict()`) also includes
`column_edges`, `row_anchors`, per-cell bboxes + confidences + line
counts, `multi_line_cells` counter, and `source` ("native" |
"ocr" | "table_transformer" | "pp_structure").

## Usage

```python
from borderless_engine import BorderlessPipeline, DocLayoutYOLOFinder

pipeline = BorderlessPipeline(
    finders=[DocLayoutYOLOFinder()],   # optional; can pass [] for whole-page fallback
    prefer_ocr=False,                   # True forces PaddleOCR even on digital PDFs
    output_dir="borderless_engine/output",
    verbose=True,
)

# Process every page in a PDF:
tables = pipeline.reconstruct_pdf("input.pdf")

# Or, when you already know the region:
t = pipeline.reconstruct_region(
    "input.pdf", page_number=4,
    region_bbox=[55, 90, 540, 640],
)
print(t.to_canonical())
```

CLI:

```bat
:: Auto-find regions, every page
python -m borderless_engine.run_engine --pdf input.pdf --output out --verbose

:: Single page, explicit region
python -m borderless_engine.run_engine --pdf input.pdf --page 4 ^
    --region 55,90,540,640 --output out

:: Scanned PDF — force OCR
python -m borderless_engine.run_engine --pdf scan.pdf --prefer-ocr --verbose
```

## How multi-line cells get merged

The hard case: a borderless table where a cell wraps across two
lines. OCR emits one entry per visual line. Naive row clustering
treats each line as a separate row.

The pipeline detects the wrap by watching the **label column**:

1. Auto-pick the leftmost mostly-non-numeric column as the "label
   column" (or the caller can pin it via `config.LABEL_COLUMN_INDEX`).
2. Start a new LOGICAL row only when the label column has content.
3. Subsequent visual rows whose label column is empty AND whose top
   edge sits within `MULTILINE_MERGE_Y_GAP_PT` (12 pt) of the previous
   row's bottom edge are merged INTO the previous logical row.
4. For each column, concatenate the words across the merged visual
   rows in y-then-x order; the result is one string per cell.

The `Cell.line_count` field surfaces how many visual lines each
merged cell occupied, for debugging.

## Region detection

Three sources, listed in order of accuracy:

| Source | Setup | Notes |
|---|---|---|
| `DocLayoutYOLOFinder` | `pip install doclayout-yolo huggingface-hub` (~600 MB weights) | Recommended; PRIMARY per the architecture spec. |
| `PPStructureFinder`   | `pip install "paddleocr[layout]"` | Falls back to V2 API if V3 unavailable. |
| Whole-page fallback   | none | Used when no finder is registered or both fail. Best when the page is mostly a single table. |

You can chain finders; the pipeline stops at the first one to find
regions. Example::

    from borderless_engine import (
        BorderlessPipeline, DocLayoutYOLOFinder, PPStructureFinder,
    )
    pipeline = BorderlessPipeline(finders=[
        DocLayoutYOLOFinder(),
        PPStructureFinder(),
    ])

## Table Transformer / PP-Structure as region SOURCES

Table Transformer's strength is **cell-grid reconstruction** within a
known table bbox, not whole-page region detection. If you have TATR
installed, the recommended pattern is:

1. Use `DocLayoutYOLOFinder` (or PP-Structure) to find table regions.
2. Pass each region's bbox to `BorderlessPipeline.reconstruct_region()`
   — this gives you our row/column clustering output.
3. Optionally, for high-accuracy cell extraction, also run
   `region_router.providers.TableTransformerProvider` on the same
   region; compare/merge with the borderless engine's output.

The borderless engine and TATR are complementary: TATR is better on
crisp scanned tables with clear cell separators; the borderless
engine is better on layouts with no separators where coordinates +
clustering are the only signal.

## Offline compliance

The module activates `lib.offline_guard.activate_offline_mode()` on
import, so HuggingFace / transformers / litellm / cloud SDKs (openai,
anthropic, google-genai, boto3) all run with the project's standard
offline env vars. No outbound calls at runtime.

## Failure modes (designed for safety)

| Symptom | Cause | What the engine returns |
|---|---|---|
| Too few visual rows (< 3) | sparse text region | `None` (caller falls back to other extractors) |
| Too few column edges (< 3) | prose layout | `None` |
| No numeric density | text-only region (e.g. paragraphs) | `None` |
| OCR fails | paddleocr crash on bad render | warning + `None` |
| Region detector fails | DocLayout-YOLO weights missing | tries next finder; whole-page fallback |

Every failure path returns a usable signal (None or partial data) so
the caller can fall back to other extractors in `table_engine/`.
