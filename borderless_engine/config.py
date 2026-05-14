"""
Tunables for the borderless-table engine.

Coordinates are in PDF points unless noted (OCR paths use pixels at the
configured render DPI, where the tolerances scale roughly linearly).
"""

from __future__ import annotations

# ── Word extraction ──────────────────────────────────────────────────────────
# DPI used to render scanned pages before PaddleOCR. 300 is a good balance
# between accuracy and speed; raise to 400 for poor scans.
OCR_RENDER_DPI                = 300
# Default OCR language passed to PaddleOCR.
OCR_LANGUAGE                  = "en"

# ── Row clustering (y-axis) ───────────────────────────────────────────────────
# Two words belong to the same VISUAL row if their y-midlines are within
# this many points. 2.5 pt is one-third of a 10 pt line; tight enough to
# separate adjacent table rows but loose enough to absorb sub-pixel drift.
ROW_Y_TOLERANCE_PT            = 2.5
# Same threshold but applied to OCR pixel coords. Scaled for 300 DPI render.
ROW_Y_TOLERANCE_PX            = 10.0
# Minimum visual rows needed before we accept a region as a table.
MIN_VISUAL_ROWS               = 3

# ── Column clustering (x-axis) ────────────────────────────────────────────────
# Two word x-starts cluster into the same column edge if they fall within
# this many points / pixels of each other.
COLUMN_X_TOLERANCE_PT         = 6.0
COLUMN_X_TOLERANCE_PX         = 20.0
# An x-position is promoted to a "column edge" only when at least this
# many distinct visual rows voted for it. Filters prose: a paragraph
# with one word per line creates unique x-starts that don't cluster;
# a table column with N rows produces the same x-start N times.
MIN_ROWS_VOTING_COLUMN        = 3
# A reconstructed table must have at least this many columns.
MIN_COLS_FOR_TABLE            = 3

# ── Multi-line cell merging ───────────────────────────────────────────────────
# Visual rows are merged into one LOGICAL row when the next visual
# row's LABEL column is empty AND the next visual row sits within this
# many points of the current row's bottom edge. Below this distance,
# the second visual row is treated as a continuation of the first
# logical row's wrapped cells.
MULTILINE_MERGE_Y_GAP_PT      = 12.0
MULTILINE_MERGE_Y_GAP_PX      = 30.0
# Which column is the "label column" — the one whose content marks a
# logical row boundary. 0 = leftmost; -1 = auto-detect (pick the
# leftmost non-numeric column).
LABEL_COLUMN_INDEX            = -1
# Skip multi-line merging when the cell text would exceed this many
# characters (likely a footer paragraph mis-classified as a cell).
MAX_MERGED_CELL_CHARS         = 500

# ── Header detection ─────────────────────────────────────────────────────────
# A row counts as a header row when ALL its cells are short and none of
# them parse as a number. We promote up to this many leading rows to
# headers.
MAX_HEADER_ROWS               = 3
# A header cell is "short" if it has at most this many words.
HEADER_MAX_WORDS_PER_CELL     = 4

# ── Validation ───────────────────────────────────────────────────────────────
# A logical data row must contain at least this many numeric cells to count
# as a real table row. Drops prose paragraphs that happen to share columns.
MIN_NUMERIC_CELLS_PER_ROW     = 1
# A reconstructed table must have at least this many logical rows.
MIN_LOGICAL_ROWS              = 2

# ── Region detection ─────────────────────────────────────────────────────────
# When the caller doesn't supply a region bbox, the engine can fall back to
# whole-page reconstruction. This is opt-in because it's slower and the
# layout-detector path is more accurate.
ENABLE_WHOLE_PAGE_FALLBACK    = True

# ── Output paths ─────────────────────────────────────────────────────────────
DEFAULT_OUTPUT_DIR            = "borderless_engine/output"
TABLE_FILE_FMT                = "tbl_p{page:03d}_r{region:02d}.json"
