"""
Row + column clustering, multi-line cell merging.

The algorithms here are deliberately spatial — they read bbox
coordinates and never look at the text content for clustering. (Text
is only used at the end for header detection and the "is this row
numeric enough to count?" filter.)

Public entry points (called by ``pipeline.py``):

  - ``cluster_rows(words, tol)``          → list of visual rows
  - ``detect_column_edges(rows, tol, ...)`` → ascending x-coordinates
  - ``assign_to_columns(rows, edges)``    → grid of column-bucketed words
  - ``merge_multiline_rows(grid, ...)``   → logical rows + multi-line stats
  - ``detect_headers(grid)``              → header_row_count
"""

from __future__ import annotations

import re
from typing import Any

from borderless_engine import config
from borderless_engine.word_extractor import Word

# Numeric cell pattern — recognises:
#   1,234   1,234.56   (45)   -12.3%   0.5   1 234.5   $1,000
_NUMERIC_RE = re.compile(
    r"""^[\s$₹€£¥]*                # optional currency symbol
        \(?[-+]?                  # optional sign / parenthesis-negative
        \d{1,3}(?:[,\s]\d{3})*    # 1,234  or  1 234
        (?:\.\d+)?                # optional decimal
        \)?                       # optional closing paren
        \s*%?\s*$
    """,
    re.VERBOSE,
)


def is_numeric_cell(text: str) -> bool:
    """True when the cell looks like a number / percent / currency value."""
    if not text:
        return False
    return bool(_NUMERIC_RE.match(text.strip()))


# ── Row clustering (y-axis) ──────────────────────────────────────────────────

def cluster_rows(words: list[Word], y_tol: float) -> list[list[Word]]:
    """Group words into VISUAL rows by y-midline proximity.

    A visual row is one printed line — even when the parent cell wraps
    across multiple lines. The multi-line merge step later promotes
    groups of visual rows into single LOGICAL rows.

    Words inside each visual row are sorted left-to-right by x0.
    Rows themselves are returned top-to-bottom (smallest y first).
    """
    if not words:
        return []

    enriched = [
        (w, (w.bbox[1] + w.bbox[3]) / 2.0)  # y-midline
        for w in words
    ]
    enriched.sort(key=lambda t: t[1])

    rows: list[list[Word]] = []
    row_y: list[float] = []     # running mean of each row's y-midline
    for w, ymid in enriched:
        if rows and abs(ymid - row_y[-1]) <= y_tol:
            rows[-1].append(w)
            # Recompute the mean so the next comparison is robust to drift.
            row_y[-1] = sum(((b.bbox[1] + b.bbox[3]) / 2.0)
                              for b in rows[-1]) / len(rows[-1])
        else:
            rows.append([w])
            row_y.append(ymid)

    for row in rows:
        row.sort(key=lambda w: w.bbox[0])
    return rows


# ── Column-edge voting (x-axis) ──────────────────────────────────────────────

def detect_column_edges(
    rows: list[list[Word]],
    x_tol:     float = config.COLUMN_X_TOLERANCE_PT,
    min_votes: int   = config.MIN_ROWS_VOTING_COLUMN,
) -> list[float]:
    """Find vertical column edges by voting on word-left-x positions.

    Each row contributes one vote per word at the word's left edge.
    Buckets of x-positions within ``x_tol`` of each other are merged;
    a bucket becomes a column edge when its votes come from at least
    ``min_votes`` distinct rows.

    Returns column-edge x-coordinates in ascending order. The clustering
    stage will assign each word to ``column_index`` = the largest
    surviving edge ≤ word.x0.
    """
    if not rows:
        return []
    points: list[tuple[float, int]] = []
    for ri, row in enumerate(rows):
        for w in row:
            points.append((w.bbox[0], ri))
    if not points:
        return []
    points.sort(key=lambda p: p[0])

    buckets: list[dict[str, Any]] = []
    for x, ri in points:
        if buckets and (x - buckets[-1]["last_x"]) <= x_tol:
            buckets[-1]["xs"].append(x)
            buckets[-1]["rows"].add(ri)
            buckets[-1]["last_x"] = x
        else:
            buckets.append({"xs": [x], "rows": {ri}, "last_x": x})

    edges: list[float] = []
    for b in buckets:
        if len(b["rows"]) < min_votes:
            continue
        sorted_xs = sorted(b["xs"])
        edges.append(sorted_xs[len(sorted_xs) // 2])  # median
    return sorted(edges)


def assign_to_columns(
    rows: list[list[Word]],
    edges: list[float],
    x_tol: float = config.COLUMN_X_TOLERANCE_PT,
) -> list[list[list[Word]]]:
    """For each visual row, slot every word into one of ``len(edges)`` columns.

    Returns a grid: ``grid[row_idx][col_idx] = [Word, Word, ...]``.
    A word belongs to column c when its x0 falls in
    ``[edges[c] - x_tol, edges[c+1])`` (the last edge extends to +inf).
    Words that fall outside every column are dropped (rare; only
    happens when the layout truly has no column structure).
    """
    n_cols = len(edges)
    if n_cols == 0:
        return [[[w] for w in row] for row in rows]
    boundaries = list(edges) + [float("inf")]
    grid: list[list[list[Word]]] = []
    for row in rows:
        cells: list[list[Word]] = [[] for _ in range(n_cols)]
        for w in row:
            x = w.bbox[0]
            col = -1
            for c in range(n_cols):
                if (boundaries[c] - x_tol) <= x < boundaries[c + 1]:
                    col = c
                    break
            if col >= 0:
                cells[col].append(w)
        grid.append(cells)
    return grid


# ── Multi-line cell merging ──────────────────────────────────────────────────

def _pick_label_column(grid: list[list[list[Word]]]) -> int:
    """Auto-detect the "label" column — the one whose presence/absence
    distinguishes a new logical row from a wrapped continuation.

    Strategy: the leftmost column whose populated cells are MOSTLY
    non-numeric. Falls back to column 0 if every column looks numeric.
    """
    if not grid:
        return 0
    n_cols = max((len(row) for row in grid), default=0)
    for c in range(n_cols):
        non_numeric = 0
        populated = 0
        for row in grid:
            if c >= len(row):
                continue
            text = " ".join(w.text for w in row[c]).strip()
            if not text:
                continue
            populated += 1
            if not is_numeric_cell(text):
                non_numeric += 1
        if populated > 0 and (non_numeric / populated) >= 0.5:
            return c
    return 0


def merge_multiline_rows(
    grid: list[list[list[Word]]],
    rows: list[list[Word]],
    y_gap_tol: float = config.MULTILINE_MERGE_Y_GAP_PT,
    label_col: int   = config.LABEL_COLUMN_INDEX,
) -> tuple[list[list[list[Word]]], int]:
    """Merge visual rows that are continuations of the previous cell into
    one LOGICAL row.

    Two patterns are recognised — both common in borderless P&L /
    balance-sheet layouts:

    Pattern A — continuation in the SAME column as the previous row::

        Visual rows BEFORE merge:
          [ "Cost of Goods", "(800)", "(720)" ]
          [ "Sold",          "",      ""      ]   ← continuation in label col
          [ "Gross Profit",  "434.5", "380.0" ]

    Pattern B — continuation with the label column blank entirely
    (numeric continuation lines for grouped totals)::

        [ "Subtotal",     "100", "200" ]
        [ "",             "30",  "40"  ]   ← rolling sub-item
        [ "Grand Total",  "130", "240" ]

    Both patterns share the structural signal: the candidate row has
    SIGNIFICANTLY FEWER populated cells than its predecessor AND sits
    within ``y_gap_tol`` of it. That's the test we now use.

    Returns (logical_grid, multi_line_cell_count). Each cell in the
    returned grid is the concatenation (in y-then-x order) of every
    visual-row cell that got merged into it.
    """
    if not grid:
        return [], 0
    if label_col < 0 or label_col >= max((len(r) for r in grid), default=0):
        label_col = _pick_label_column(grid)

    n_cols = max((len(row) for row in grid), default=0)
    # Threshold: a candidate continuation must have at most this fraction
    # of the previous row's populated-cell count. 0.5 = "≤ half as many
    # cells populated as the row above". Sparse continuation lines fit
    # easily; full data rows do not.
    CONTINUATION_DENSITY_FRAC = 0.5

    logical: list[list[list[Word]]] = []
    # Track which visual-row index produced each logical row so we can
    # compare y-gaps against the row JUST ABOVE, not the merged result.
    logical_source_idx: list[int] = []
    multi_line_count = 0

    for vi, vrow in enumerate(grid):
        cells = list(vrow) + [[] for _ in range(n_cols - len(vrow))]
        n_populated = sum(1 for c in cells if c)

        if not logical:
            logical.append([list(c) for c in cells])
            logical_source_idx.append(vi)
            continue

        prev_idx = logical_source_idx[-1]
        prev_cells = logical[-1]
        prev_populated = sum(1 for c in prev_cells if c)

        # Y-gap check: top of this row vs. bottom of the previous SOURCE
        # row (the visual row that started the current logical row).
        # Using the source row's y avoids the gap inflating as we keep
        # merging continuation lines.
        prev_y_bottom = _row_bottom(rows[prev_idx])
        # If the previous logical row also absorbed continuations, the
        # last visual row's bottom is what really matters for proximity.
        for inter_vi in range(prev_idx + 1, vi):
            prev_y_bottom = max(prev_y_bottom, _row_bottom(rows[inter_vi]))
        this_y_top = _row_top(rows[vi])
        y_close = (this_y_top - prev_y_bottom) <= y_gap_tol

        # Density check: continuation rows have far fewer populated cells.
        density_threshold = max(
            1, int(prev_populated * CONTINUATION_DENSITY_FRAC)
        )
        is_sparse = n_populated <= density_threshold

        if y_close and is_sparse and prev_populated >= 2:
            # Merge: append every populated cell into the matching column
            # of the previous logical row.
            target = logical[-1]
            for c in range(n_cols):
                if cells[c]:
                    target[c].extend(cells[c])
                    multi_line_count += 1
            continue

        # Otherwise — new logical row.
        logical.append([list(c) for c in cells])
        logical_source_idx.append(vi)

    return logical, multi_line_count


def _row_top(row: list[Word]) -> float:
    return min((w.bbox[1] for w in row), default=0.0)


def _row_bottom(row: list[Word]) -> float:
    return max((w.bbox[3] for w in row), default=0.0)


# ── Header detection ─────────────────────────────────────────────────────────

def detect_header_row_count(
    logical_grid: list[list[list[Word]]],
    max_header_rows: int = config.MAX_HEADER_ROWS,
    max_words_per_header_cell: int = config.HEADER_MAX_WORDS_PER_CELL,
) -> int:
    """Count the leading rows that look like column headers.

    Heuristic: a header row has every populated cell short (≤
    ``max_words_per_header_cell`` words) AND none of its cells parse
    as a number. The first row that fails either test marks the
    boundary between headers and data.
    """
    headers = 0
    for row in logical_grid[:max_header_rows]:
        all_short = True
        any_numeric = False
        for cell in row:
            text = " ".join(w.text for w in cell).strip()
            if not text:
                continue
            if len(text.split()) > max_words_per_header_cell:
                all_short = False
            if is_numeric_cell(text):
                any_numeric = True
        if all_short and not any_numeric:
            headers += 1
        else:
            break
    return headers


# ── Cell-to-string ───────────────────────────────────────────────────────────

def cell_text(cell: list[Word]) -> str:
    """Flatten a (possibly multi-line) cell to a single-line string.

    Words are joined in y-then-x order. Multi-line cells become one
    space-joined string — the line break information is preserved in
    ``Cell.line_count`` upstream, not in the text.
    """
    if not cell:
        return ""
    cell = sorted(cell, key=lambda w: ((w.bbox[1] + w.bbox[3]) / 2.0,
                                         w.bbox[0]))
    return " ".join(w.text for w in cell).strip()


def cell_bbox(cell: list[Word]) -> list[float]:
    """Smallest enclosing bbox over every word in the cell."""
    if not cell:
        return [0.0, 0.0, 0.0, 0.0]
    return [
        min(w.bbox[0] for w in cell),
        min(w.bbox[1] for w in cell),
        max(w.bbox[2] for w in cell),
        max(w.bbox[3] for w in cell),
    ]


def cell_confidence(cell: list[Word]) -> float:
    """Mean word confidence (1.0 for native; OCR conf otherwise)."""
    if not cell:
        return 0.0
    return sum(w.confidence for w in cell) / len(cell)


__all__ = [
    "is_numeric_cell",
    "cluster_rows",
    "detect_column_edges",
    "assign_to_columns",
    "merge_multiline_rows",
    "detect_header_row_count",
    "cell_text",
    "cell_bbox",
    "cell_confidence",
]
