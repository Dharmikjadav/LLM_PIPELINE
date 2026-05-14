"""
Central configuration for the PDF Parser Engine.
All tunable parameters live here — change once, affects the entire pipeline.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_OUTPUT_DIR = "output"
IMAGE_OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, "images")
JSON_OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, "json")

# ── PDF type detection ─────────────────────────────────────────────────────────
# Number of pages sampled when classifying digital vs scanned PDF (evenly spaced).
PDF_TYPE_SAMPLE_PAGES = 5

# ── Heading Detection ──────────────────────────────────────────────────────────
# Font size below this is never treated as a heading.
HEADING_MIN_FONT_SIZE = 13.0
# Standard deviations above the mean font size to flag as a heading candidate.
HEADING_SIZE_STDEV_MULTIPLIER = 1.5
# Maximum word count for an ALL-CAPS line to be treated as a heading.
HEADING_ALLCAPS_MAX_WORDS = 8
# Maximum heading levels to assign (H1 / H2 / H3).
HEADING_MAX_LEVELS = 3

# ── Layout ─────────────────────────────────────────────────────────────────────
# Fraction of page height treated as the header zone (top).
LAYOUT_HEADER_ZONE_FRACTION = 0.08
# Fraction of page height treated as the footer zone (bottom).
LAYOUT_FOOTER_ZONE_FRACTION = 0.08
# Minimum horizontal gap (points) between x-clusters to split into columns.
LAYOUT_COLUMN_GAP_THRESHOLD = 40.0

# ── Images ─────────────────────────────────────────────────────────────────────
# Images smaller than this (in either dimension) are discarded as artifacts.
IMAGE_MIN_DIMENSION_PX = 50
# Images larger than this (MB, uncompressed) are skipped to protect memory.
MAX_IMAGE_SIZE_MB = 10

# Content-aware "text image" filter — drop logos, photos, signatures, and
# decorative graphics so only data-bearing images (charts, tables-as-images,
# infographics, diagrams with labels, screenshots) end up on disk.
# Cheap structural checks (logo-size, signature aspect, tiny area) always
# run when FILTER_NON_TEXT_IMAGES is True. The OCR-based "does this image
# contain readable text?" check is OPT-IN via IMAGE_FILTER_USE_OCR.
# Default OFF because PaddleOCR on every embedded image was the single
# largest CPU/RAM hog during PDF parsing — a 100-page report with ~5
# images/page meant 500 OCR calls = 15+ minutes of CPU + ~500 MB RAM held
# by the model. Vision_engine renders WHOLE pages independently so charts
# still get analysed downstream; per-image OCR was rarely worth its cost.
FILTER_NON_TEXT_IMAGES         = True
IMAGE_FILTER_USE_OCR           = False   # NEW — set True to restore the
                                         # PaddleOCR-based filter (slow!)
MIN_TEXT_CHARS_PER_IMAGE       = 15      # OCR alphanumeric chars to qualify
IMAGE_LOGO_MAX_DIM             = 200     # both dims <= this → assume logo
IMAGE_SIGNATURE_MIN_ASPECT     = 4.0     # long/short ratio for signature lines
IMAGE_SIGNATURE_MAX_SHORT_SIDE = 80
IMAGE_MIN_TEXT_AREA_PX         = 10_000  # below ~100×100, OCR is unreliable

# ── Tables ─────────────────────────────────────────────────────────────────────
# pdfplumber snap tolerance when detecting table lines.
TABLE_SNAP_TOLERANCE = 3
# pdfplumber join tolerance when merging nearby lines into a single edge.
TABLE_JOIN_TOLERANCE = 3

# ── OCR ────────────────────────────────────────────────────────────────────────
# Render DPI used by the new OCR pipeline (extractors/ocr_router.py).
# 300 is the OCR sweet spot for clean digital scans on Latin scripts;
# 500 is used for low-quality scans (poor contrast, blur, faint photocopies).
# 600 is the practical ceiling — image size grows quadratically and OCR
# accuracy plateaus.
OCR_RENDER_DPI              = 300
OCR_RENDER_DPI_HIGH_QUALITY = 500

# Engine preference. "surya" routes every OCR-needed page (scanned, mixed,
# table) to Surya when surya-ocr is installed; PaddleOCR is the transparent
# fallback if Surya isn't importable or fails at runtime. "auto" prefers
# Surya only for low-quality scans (the original Phase-2 behaviour).
# "paddleocr" forces PaddleOCR everywhere.
#
# Surya install: pip install -r pdf_parser/requirements-advanced.txt (~3 GB).
# First-page latency: ~6-10 s model load. Per-page: ~2-4 s on GPU. CPU is
# slower (~6-8 s/page) — set OCR_BATCH_SIZE=4 on CPU.
OCR_ENGINE = "surya"

# PaddleOCR knobs (also read by the legacy ocr_extractor entry point).
OCR_LANGUAGE      = "en"
OCR_USE_ANGLE_CLS = True

# Renderer backend: "auto" picks pypdfium2 when installed, fitz otherwise.
RENDER_BACKEND = "auto"

# Phase 2: batched Surya dispatch. Each chunk runs in one GPU forward pass;
# 8 is a good default on a 16 GB-class GPU. Drop to 4 on smaller cards.
# Only matters when OCR_ENGINE picks Surya for at least some pages.
OCR_BATCH_SIZE = 8

# Phase 2: rebuild reading order on multi-column pages so raw_text follows
# left-column-then-right-column flow instead of fitz's default y-then-x walk.
# Single-column pages are unaffected (the reconstructor short-circuits).
READING_ORDER_RECONSTRUCT = True

# Phase 2: OCR each embedded image on `mixed` pages (chart labels, diagram
# annotations, etc.). Captured into metadata["regional_ocr"]; NOT folded
# into raw_text by default to avoid double-counting digital text.
OCR_REGIONAL_FOR_MIXED = True
# Min embedded-image side length (px) to bother OCRing. Tiny images
# (logos, bullets, dividers) are rarely worth the call.
REGIONAL_OCR_MIN_DIM_PX = 80
