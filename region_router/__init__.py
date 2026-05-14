"""
region_router — layout detection + region routing for the PageIndex pipeline.

Architecture
────────────
    PDF
     │
     ▼  PyMuPDF / pdfium rendering            (page_classifier already does this)
     │
     ▼  Layout Detection                      (this module)
     │     - HeuristicLayoutDetector (default, no extra deps)
     │     - PPStructureLayoutDetector (optional)
     │     - DocLayoutYOLODetector    (stub)
     │
     ▼  Region Routing                        (this module)
     │     Region → matching RegionProvider:
     │       TEXT            → TextProvider / OCRTextProvider
     │       TABLE_BORDERED  → BorderedTableProvider
     │       TABLE_BORDERLESS→ BorderlessTableProvider
     │       CHART/DIAGRAM   → ChartProvider (qwen2.5-vl)
     │       FIGURE/FORM     → ChartProvider
     │       COMPLEX         → MinerUProvider (stub) — escalation only
     │
     ▼  Structured JSON                       (output/regions/page_NNN.json)
     │
     ▼  Hierarchical PageIndex                (existing tree_index/)
     │
     ▼  Metadata Retrieval                    (existing query.py)
     │
     ▼  Ollama QA                             (existing qa_engine/)

Constraints preserved:
  - NO vector databases
  - NO OCR text flattening (every region keeps line/word bboxes)
  - Layout hierarchy preserved (regions, columns, reading order)
  - Coordinates preserved at region, line, and word level

See ``region_router/README.md`` for full architecture details, plug-in
points for Table Transformer / MinerU, and the integration plan.
"""

# ── Fully-offline mode — propagated so importing this package is enough ──────
# Setting these env vars BEFORE the heavy provider/detector imports below is
# what stops huggingface_hub / transformers / docling / marker from probing
# the network when their classes are instantiated. The guard is idempotent.
from lib.offline_guard import activate_offline_mode  # noqa: E402
activate_offline_mode()

from region_router.models import (
    PageRegions,
    Region,
    RegionType,
)
from region_router.detectors import (
    DocLayoutYOLODetector,
    HeuristicLayoutDetector,
    LayoutDetector,
    LiteParseLayoutDetector,
    PPStructureLayoutDetector,
)
from region_router.providers import (
    BorderedTableProvider,
    BorderlessTableProvider,
    ChartProvider,
    DoclingProvider,
    LiteParseTableProvider,
    LiteParseTextProvider,
    MarkerMarkdownProvider,
    MinerUProvider,
    OCRTextProvider,
    RegionProvider,
    TableTransformerProvider,
    TextProvider,
)
from region_router.renderers import (
    available_backends,
    render_page,
    render_page_to_path,
)
from region_router.router import RegionRouter, build_default_router

__all__ = [
    # Data model
    "Region",
    "RegionType",
    "PageRegions",
    # Detectors
    "LayoutDetector",
    "HeuristicLayoutDetector",
    "PPStructureLayoutDetector",
    "DocLayoutYOLODetector",
    "LiteParseLayoutDetector",
    # Providers
    "RegionProvider",
    "TextProvider",
    "OCRTextProvider",
    "BorderedTableProvider",
    "BorderlessTableProvider",
    "ChartProvider",
    "TableTransformerProvider",
    "MinerUProvider",
    "MarkerMarkdownProvider",
    "DoclingProvider",
    "LiteParseTextProvider",
    "LiteParseTableProvider",
    # Renderers
    "render_page",
    "render_page_to_path",
    "available_backends",
    # Orchestrator
    "RegionRouter",
    "build_default_router",
]
