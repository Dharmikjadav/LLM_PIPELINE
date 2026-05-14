"""Default I/O paths and tunable thresholds for the KPI extractor.

Kept separate from ``run_extractor.py`` so other modules can read these
constants without picking up CLI-only state.
"""

from __future__ import annotations

# ── I/O defaults ──────────────────────────────────────────────────────────────
DEFAULT_PAGES_DIR  = "output"                 # pdf_parser output
DEFAULT_TABLES_DIR = "table_engine/output"    # table_engine output
DEFAULT_OUTPUT_DIR = "kpi_engine/output"
DEFAULT_TREE_PATH  = "tree_index/output/tree_index.json"   # optional, for section names

# ── Confidence floors ─────────────────────────────────────────────────────────
# A KPI row only ships with confidence >= MIN_CONFIDENCE. The per-source
# defaults below are the values assigned at extraction time; the dedupe
# step keeps the highest-confidence row per (doc, page, kpi, year, value).
TABLE_CONFIDENCE_BASE      = 0.85   # exact label match in a table cell
PROSE_WITH_YEAR_CONFIDENCE = 0.75   # regex hit in body text + nearby year
PROSE_NO_YEAR_CONFIDENCE   = 0.55
MIN_CONFIDENCE             = 0.40

# ── Numeric heuristics ────────────────────────────────────────────────────────
# Window of characters around a prose hit that we keep as the ``context`` field
# (also used for year detection on prose).
CONTEXT_WINDOW_CHARS = 200
