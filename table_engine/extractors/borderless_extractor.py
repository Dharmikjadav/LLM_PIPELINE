"""
Borderless-table extractor — word-position clustering fallback.

Why this exists
───────────────
Camelot lattice needs cell borders. Camelot stream + pdfplumber "text" mode
read whitespace gaps but routinely miss financial-statement-style borderless
tables: a label column on the left and 2–6 right-aligned numeric columns on
the right, with NO horizontal rules, NO vertical rules, and column gaps that
are only 2–4 characters wide. These are the dominant table shape in:

  - consolidated P&L / balance-sheet / cash-flow statements
  - KPI dashboards / quarter-over-quarter comparison blocks
  - notes-to-accounts breakdowns

This extractor reconstructs them by:

  1. Pulling every word's (x0, y0, x1, y1) bounding box from pdfplumber.
  2. Clustering words into rows by y-midline (tolerance configurable).
  3. Detecting candidate column edges from word x-starts — a column edge is
     an x-coordinate where multiple rows have a word start within a small
     neighbourhood.
  4. Requiring ≥``MIN_NUMERIC_CELLS_PER_ROW`` numeric cells per row and
     ≥``MIN_ROWS_FOR_BORDERLESS`` qualifying rows total before emitting a
     table — keeps prose blocks out of the result set.

Designed as a FALLBACK. The orchestrator should only run this when camelot
and pdfplumber have both returned nothing for the page. When they HAVE
found tables, this extractor's bboxes would just be dedup-eliminated by
``utils.deduplicator.deduplicate`` against the higher-confidence results.

The extractor is conservative on purpose: precision > recall. A wrong
table is harder to debug than a missing one because the LLM downstream
will dutifully cite numbers from a fabricated grid.
"""

from __future__ import annotations

import re
import warnings

from table_engine.models.table_data import ExtractedTable

# ── Tunables (deliberately not in config.py so the fallback nature is local) ──
# Two words on the same visual row have y-midlines within this many points.
_ROW_Y_TOLERANCE_PT      = 3.0
# Two column edges within this many points are treated as the same column.
_COLUMN_X_TOLERANCE_PT   = 6.0
# Minimum number of rows whose word x-starts cluster at a given x for that x
# to qualify as a column edge.
_MIN_ROWS_VOTING_COLUMN  = 3
# A candidate row must contain at least this many numeric cells to count as a
# table row. Rules out prose paragraphs that happen to align horizontally.
_MIN_NUMERIC_CELLS_PER_ROW = 2
# A page must yield at least this many table rows for the result to be emitted.
_MIN_ROWS_FOR_BORDERLESS = 3
# A table needs at least this many columns. 2 = label + 1 numeric column.
_MIN_COLS_FOR_BORDERLESS = 3
# Confidence assigned to borderless extractions. Lower than plumber (0.70)
# and stream (0.55) so the deduplicator prefers other methods when they
# also fired — even though the orchestrator only invokes this as a fallback,
# being explicit about ranking is cheap insurance.
_BORDERLESS_CONFIDENCE   = 0.50

# Matches numbers with optional thousands separator, decimal, sign, percent,
# and parenthesised negatives — the shapes seen in financial tables.
#   1,234   1,234.56   (45)   -12.3%   0.5
_NUMERIC_RE = re.compile(
    r"""^[\s]*                     # optional leading space
        \(?                        # optional opening paren (negative)
        [-+]?                      # optional sign
        \d{1,3}(?:[,\s]\d{3})*     # 1,234  or  1 234
        (?:\.\d+)?                 # optional decimal
        \)?                        # optional closing paren
        %?                         # optional percent
        [\s]*$
    """,
    re.VERBOSE,
)


def extract_borderless(pdf_path: str, pages: list[int]) -> list[ExtractedTable]:
    """Reconstruct borderless tables on the given 1-based pages.

    Returns an empty list on any failure (PDF unopenable, no words, no
    qualifying rows). Per-page failures are swallowed with a warning so a
    single bad page never aborts batch extraction.
    """
    if not pages:
        return []

    try:
        import pdfplumber  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "pdfplumber is not installed. Run: pip install pdfplumber"
        ) from exc

    try:
        pdf = pdfplumber.open(pdf_path)
    except Exception as exc:
        warnings.warn(f"[borderless] cannot open {pdf_path}: {exc}")
        return []

    results: list[ExtractedTable] = []
    with pdf:
        for page_num in pages:
            idx = page_num - 1
            if idx < 0 or idx >= len(pdf.pages):
                continue
            try:
                page_tables = _extract_page(pdf.pages[idx], page_num)
                results.extend(page_tables)
            except Exception as exc:
                warnings.warn(f"[borderless] page {page_num}: {exc}")
    return results


# ── Per-page reconstruction ───────────────────────────────────────────────────

def _extract_page(plumber_page, page_num: int) -> list[ExtractedTable]:
    """Reconstruct table(s) on a single page from word positions."""
    try:
        words = plumber_page.extract_words(
            keep_blank_chars=False,
            use_text_flow=False,
            extra_attrs=["fontname", "size"],
        ) or []
    except Exception as exc:
        warnings.warn(f"[borderless] page {page_num}: extract_words failed — {exc}")
        return []

    if len(words) < _MIN_ROWS_FOR_BORDERLESS * _MIN_COLS_FOR_BORDERLESS:
        return []

    rows = _cluster_rows(words)
    if len(rows) < _MIN_ROWS_FOR_BORDERLESS:
        return []

    column_edges = _detect_column_edges(rows)
    if len(column_edges) < _MIN_COLS_FOR_BORDERLESS:
        return []

    grid_rows = _assign_words_to_columns(rows, column_edges)

    # Filter to rows that look table-like (label + numerics). Keeps a single
    # contiguous block of qualifying rows — discards prose rows that happen
    # to align with the column grid by accident.
    table_rows = _filter_table_rows(grid_rows)
    if len(table_rows) < _MIN_ROWS_FOR_BORDERLESS:
        return []

    bbox = _compute_bbox(table_rows)
    rows_text = [[cell for cell in row["cells"]] for row in table_rows]
    col_count = len(column_edges)

    et = ExtractedTable(
        table_id=f"tbl_{page_num:03d}_00",  # final id reassigned by orchestrator
        page_number=page_num,
        title="",
        headers=[],
        rows=rows_text,
        units="",
        bbox=bbox,
        confidence=_BORDERLESS_CONFIDENCE,
        extraction_method="borderless_cluster",
        metadata={
            "col_count":          col_count,
            "row_count":          len(rows_text),
            "column_edges":       [round(x, 2) for x in column_edges],
            "numeric_density":    _numeric_density(rows_text),
            "extractor":          "borderless_cluster",
        },
    )
    return [et]


# ── Step 1: cluster words into rows by y-midline ──────────────────────────────

def _cluster_rows(words: list[dict]) -> list[dict]:
    """Group words into rows. Returns a list of ``{"y": float, "words": [...]}``
    dicts sorted top-to-bottom (smallest y first in PDF coords)."""
    if not words:
        return []

    # Compute y-midline for each word; pdfplumber's coord origin is top-left,
    # so smaller top = higher on page.
    enriched = []
    for w in words:
        y_mid = (w["top"] + w["bottom"]) / 2.0
        enriched.append({**w, "_y_mid": y_mid})
    enriched.sort(key=lambda w: w["_y_mid"])

    rows: list[dict] = []
    for w in enriched:
        if rows and abs(w["_y_mid"] - rows[-1]["y"]) <= _ROW_Y_TOLERANCE_PT:
            rows[-1]["words"].append(w)
        else:
            rows.append({"y": w["_y_mid"], "words": [w]})

    # Sort words inside each row left-to-right and refresh row y to the mean
    # of its words (drift after clustering).
    for row in rows:
        row["words"].sort(key=lambda w: w["x0"])
        row["y"] = sum(w["_y_mid"] for w in row["words"]) / len(row["words"])
    return rows


# ── Step 2: detect column edges from word x-starts ────────────────────────────

def _detect_column_edges(rows: list[dict]) -> list[float]:
    """Find x-coordinates where many rows have a word starting nearby.

    Algorithm:
      1. For each row, list every word's x0.
      2. Bucket those x0 values by ``_COLUMN_X_TOLERANCE_PT``.
      3. Keep buckets that received x0 votes from at least
         ``_MIN_ROWS_VOTING_COLUMN`` distinct rows.
      4. Return the median x0 of each surviving bucket, sorted ascending.

    The "distinct rows" requirement is what filters prose: a paragraph
    with N words on N rows produces unique x0 values that don't cluster,
    while a table with 8 numeric rows has the same 4 column-start x0s
    repeated 8 times.
    """
    if not rows:
        return []

    # Build (x0, row_index) pairs.
    points: list[tuple[float, int]] = []
    for ri, row in enumerate(rows):
        for w in row["words"]:
            points.append((w["x0"], ri))
    if not points:
        return []

    points.sort(key=lambda p: p[0])

    buckets: list[dict] = []
    for x0, ri in points:
        if buckets and (x0 - buckets[-1]["xs"][-1]) <= _COLUMN_X_TOLERANCE_PT:
            buckets[-1]["xs"].append(x0)
            buckets[-1]["rows"].add(ri)
        else:
            buckets.append({"xs": [x0], "rows": {ri}})

    edges: list[float] = []
    for b in buckets:
        if len(b["rows"]) >= _MIN_ROWS_VOTING_COLUMN:
            sorted_xs = sorted(b["xs"])
            median_x = sorted_xs[len(sorted_xs) // 2]
            edges.append(median_x)
    return sorted(edges)


# ── Step 3: assign each row's words to columns ────────────────────────────────

def _assign_words_to_columns(
    rows: list[dict],
    column_edges: list[float],
) -> list[dict]:
    """Slot each row's words into column-aligned cells.

    A word belongs to column ``c`` when its x0 falls in
    ``[edges[c], edges[c+1])``. Words sharing a cell are joined with a single
    space. Missing columns become "".
    """
    n_cols = len(column_edges)
    # Open intervals: last column extends to +inf.
    boundaries = list(column_edges) + [float("inf")]
    grid: list[dict] = []
    for row in rows:
        cells: list[list[str]] = [[] for _ in range(n_cols)]
        for w in row["words"]:
            x0 = w["x0"]
            # Find the column index — last edge that is <= x0.
            col = -1
            for c in range(n_cols):
                if boundaries[c] - _COLUMN_X_TOLERANCE_PT <= x0 < boundaries[c + 1]:
                    col = c
                    break
            if col < 0:
                continue
            cells[col].append(w["text"])
        grid.append({
            "y":     row["y"],
            "words": row["words"],
            "cells": [" ".join(parts).strip() for parts in cells],
        })
    return grid


# ── Step 4: filter to table-like rows ─────────────────────────────────────────

def _filter_table_rows(grid_rows: list[dict]) -> list[dict]:
    """Keep the longest contiguous block of rows with ≥ ``_MIN_NUMERIC_CELLS_PER_ROW``
    numeric cells. Discards leading/trailing prose."""
    flags = [_row_is_tableish(r["cells"]) for r in grid_rows]

    # Find the longest run of True flags.
    best_start, best_len = -1, 0
    i = 0
    while i < len(flags):
        if not flags[i]:
            i += 1
            continue
        j = i
        while j < len(flags) and flags[j]:
            j += 1
        if (j - i) > best_len:
            best_len = j - i
            best_start = i
        i = j

    if best_start < 0 or best_len < _MIN_ROWS_FOR_BORDERLESS:
        return []
    return grid_rows[best_start:best_start + best_len]


def _row_is_tableish(cells: list[str]) -> bool:
    """A row counts as a table row when it has ≥ N numeric-looking cells AND
    has at least one non-numeric cell (the row label / category)."""
    n_numeric = sum(1 for c in cells if _NUMERIC_RE.match(c))
    if n_numeric < _MIN_NUMERIC_CELLS_PER_ROW:
        return False
    n_text = sum(1 for c in cells if c and not _NUMERIC_RE.match(c))
    return n_text >= 1


def _numeric_density(rows: list[list[str]]) -> float:
    """Share of cells that are numeric — useful diagnostic in metadata."""
    total = sum(len(r) for r in rows)
    if total == 0:
        return 0.0
    numeric = sum(1 for r in rows for c in r if _NUMERIC_RE.match(c))
    return round(numeric / total, 3)


# ── Bbox ──────────────────────────────────────────────────────────────────────

def _compute_bbox(rows: list[dict]) -> list[float]:
    """Smallest enclosing bbox over all words in the filtered rows."""
    xs0, ys0, xs1, ys1 = [], [], [], []
    for row in rows:
        for w in row["words"]:
            xs0.append(w["x0"])
            ys0.append(w["top"])
            xs1.append(w["x1"])
            ys1.append(w["bottom"])
    if not xs0:
        return [0.0, 0.0, 0.0, 0.0]
    return [min(xs0), min(ys0), max(xs1), max(ys1)]
