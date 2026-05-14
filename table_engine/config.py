"""
Central configuration for the Table Intelligence Engine (Step 7).
All tunable parameters live here — change once, affects the entire pipeline.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
TABLE_OUTPUT_DIR = os.path.join("table_engine", "output")
TABLE_JSON_DIR   = os.path.join(TABLE_OUTPUT_DIR, "json")
TABLE_IMAGE_DIR  = os.path.join(TABLE_OUTPUT_DIR, "images")

# ── Camelot Lattice (bordered tables) ─────────────────────────────────────────
# Scale factor for line detection — higher = fewer, thicker lines detected.
LATTICE_LINE_SCALE   = 15
LATTICE_COPY_TEXT    = ["h", "v"]  # copy text from both horizontal and vertical spans
LATTICE_SHIFT_TEXT   = ["l", "t"]  # align text to left/top of cell

# ── Camelot Stream (borderless tables) ────────────────────────────────────────
# Tolerance for detecting column edges from whitespace gaps.
STREAM_EDGE_TOL  = 50
# Tolerance for clustering text into rows.
STREAM_ROW_TOL   = 2
# Auto-detect columns via whitespace (None = automatic).
STREAM_COLUMNS   = None

# ── pdfplumber ────────────────────────────────────────────────────────────────
SNAP_TOLERANCE = 3
JOIN_TOLERANCE = 3

# ── Deduplication ─────────────────────────────────────────────────────────────
# Minimum IoU (intersection-over-union) of bboxes to consider two tables the same.
BBOX_IOU_THRESHOLD = 0.7

# ── Validation ────────────────────────────────────────────────────────────────
# Tables with fewer rows / cols than these are discarded.
MIN_ROWS = 1
MIN_COLS = 2

# ── Title Detection ───────────────────────────────────────────────────────────
# Maximum distance (PDF points) above a table bbox to look for a title line.
TITLE_SEARCH_DISTANCE_PT = 50

# ── Extraction confidence by method ───────────────────────────────────────────
METHOD_CONFIDENCE: dict[str, float] = {
    "camelot_lattice":   0.95,
    "camelot_stream":    0.55,   # was 0.75 — stream over-extracts prose / lists
                                 # as 2-col tables, so dedupe should prefer
                                 # lattice/plumber when they overlap.
    "plumber":           0.70,
    # Coordinate-aware borderless reconstruction (borderless_engine package).
    # Slightly above the legacy borderless_cluster fallback because of the
    # multi-line cell merge + header detection — but still below plumber so
    # the deduplicator prefers ruled-table sources when both fire.
    "borderless_engine": 0.65,
    # Legacy borderless fallback: invoked only when both the new engine
    # AND the rest of the cascade decline. Kept for safety on edge cases
    # the new engine's stricter thresholds reject.
    "borderless_cluster": 0.50,
}
