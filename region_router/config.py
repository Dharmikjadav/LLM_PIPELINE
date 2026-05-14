"""
Central configuration for the region-routing layer.

All tunables in one place so a single change re-tunes the whole layer.
"""

from __future__ import annotations

import os

# ── Output paths ─────────────────────────────────────────────────────────────
REGION_OUTPUT_DIR_NAME = "regions"            # placed under run output_dir
REGION_PAGE_FILE_FMT   = "page_{page:03d}.json"
REGION_INDEX_FILE      = "_regions_index.json"

# ── Reading-order detection ───────────────────────────────────────────────────
# Two regions belong to the same horizontal band when their vertical centres
# fall within this many PDF points of each other. 6 pt is one line of body
# text at 10-12 pt font; tight enough to keep paragraphs together, loose
# enough to merge wrapped lines.
BAND_Y_TOLERANCE_PT     = 6.0
# Column gap (as fraction of page width) above which we split bands into
# separate columns. 0.05 = 5 % of page width — narrower than typical
# inter-column gutters (~10 %) so we don't over-split paragraphs with
# table-of-contents-style spacing.
COLUMN_GAP_FRAC         = 0.05

# ── Region overlap resolution ────────────────────────────────────────────────
# When two regions overlap by more than this IoU, the lower-priority one is
# dropped. Priority order (highest first) is set in detectors.py.
OVERLAP_IOU_THRESHOLD   = 0.50

# ── Heuristic detector — text-block detection ────────────────────────────────
# Minimum number of characters in a text block before it counts as a TEXT
# region (vs. noise / page numbers).
MIN_TEXT_BLOCK_CHARS    = 10
# Minimum bbox area in points² for a region to qualify. Filters page-number
# fragments, decorative whitespace, etc.
MIN_REGION_AREA_PT2     = 100.0

# ── Header / footer detection ────────────────────────────────────────────────
# Top/bottom strip of the page (fraction of height) where small text blocks
# are reclassified as HEADER / FOOTER instead of TEXT. Matches what the
# pdf_parser layout extractor already does in its own pass.
HEADER_BAND_FRAC        = 0.07
FOOTER_BAND_FRAC        = 0.07

# ── Fallback routing ─────────────────────────────────────────────────────────
# When a region's classification confidence is below this, the router escalates
# to the MinerU provider (if registered).
COMPLEX_FALLBACK_CONF   = 0.30

# ── Concurrency ──────────────────────────────────────────────────────────────
# Parallel page processing inside ``RegionRouter.process_pdf``. Detection and
# provider calls are CPU-bound or GPU-serialized (Ollama), so a small fan-out
# overlaps render/parse with provider work.
ROUTER_PAGE_WORKERS = max(1, (os.cpu_count() or 4) - 1)

# ── Optional provider model defaults ─────────────────────────────────────────
# Used only when the corresponding provider is registered. Loading the actual
# model happens lazily inside each provider.
TATR_DETECTION_MODEL  = "microsoft/table-transformer-detection"
TATR_STRUCTURE_MODEL  = "microsoft/table-transformer-structure-recognition-v1.1-all"
TATR_DEVICE           = os.environ.get("TATR_DEVICE", "cuda")

MINERU_DEVICE         = os.environ.get("MINERU_DEVICE", "cuda")
MINERU_LAYOUT_MODEL   = os.environ.get("MINERU_LAYOUT_MODEL", "")

# Default chart provider model — leave None to inherit the project-wide
# vision-engine default (typically qwen2.5vl:3b).
CHART_VISION_MODEL    = os.environ.get("CHART_VISION_MODEL", "")
