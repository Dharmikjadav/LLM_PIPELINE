"""
borderless_engine — coordinate-aware borderless-table reconstruction.

Pipeline (matches the architecture spec)::

    1. detect table region
    2. detect text boxes
    3. word-level OCR (PaddleOCR for scanned, pdfplumber for digital)
    4. row clustering        (y-axis)
    5. column clustering     (x-axis voting)
    6. structured reconstruction (multi-line merge + headers + JSON)

The output JSON shape matches the spec exactly::

    {
        "type":       "table",
        "headers":    [...],
        "rows":       [[...], ...],
        "bbox":       [x0, y0, x1, y1],
        "confidence": 0.97,
        "page":       4
    }

See ``borderless_engine/README.md`` for full details.
"""

# Activate offline guards before any heavy import (paddleocr, transformers).
from lib.offline_guard import activate_offline_mode
activate_offline_mode()

from borderless_engine.models import BorderlessTable, Cell
from borderless_engine.word_extractor import (
    Word,
    extract_words,
    extract_words_native,
    extract_words_ocr,
)
from borderless_engine.clustering import (
    assign_to_columns,
    cell_bbox,
    cell_confidence,
    cell_text,
    cluster_rows,
    detect_column_edges,
    detect_header_row_count,
    is_numeric_cell,
    merge_multiline_rows,
)
from borderless_engine.pipeline import (
    BorderlessPipeline,
    DocLayoutYOLOFinder,
    PPStructureFinder,
    RegionFinder,
    TableRegion,
)

__all__ = [
    # Data model
    "BorderlessTable",
    "Cell",
    "Word",
    "TableRegion",
    # Word extraction
    "extract_words",
    "extract_words_native",
    "extract_words_ocr",
    # Clustering primitives
    "cluster_rows",
    "detect_column_edges",
    "assign_to_columns",
    "merge_multiline_rows",
    "detect_header_row_count",
    "is_numeric_cell",
    "cell_text",
    "cell_bbox",
    "cell_confidence",
    # Orchestration
    "BorderlessPipeline",
    "RegionFinder",
    "DocLayoutYOLOFinder",
    "PPStructureFinder",
]
