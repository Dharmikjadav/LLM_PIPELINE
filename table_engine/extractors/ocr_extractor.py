"""
PaddleOCR-based table extractor for scanned PDF pages.

For pages with no selectable text the extractor:
1. Renders the page to a high-DPI PNG.
2. Runs PaddleOCR to get per-line text bounding boxes.
3. Clusters OCR blocks into rows by Y-centroid (visual rows).
4. Votes on column edges from each row's word x-starts — same algorithm as
   ``borderless_extractor`` for digital PDFs. Replaces the prior
   "X-centroid sort + pad short rows" approach that flattened borderless
   tables (a 4-col table with a missing cell in row 2 used to come out
   as a 3-col row aligned to the wrong columns).
5. Assigns each line to a column by its left edge, joining multiple lines
   that fall in the same cell (wrapped text reconstruction).
6. Builds a rectangular grid; computes column count from the detected
   edges, not the longest row.
7. Wraps the result in an ExtractedTable with method="ocr".

When fewer than ``_MIN_VOTES_FOR_COLUMN`` rows agree on a column edge —
the page is prose, not a table — the extractor falls back to the legacy
flat-grid path so we don't lose pages that happen to OCR cleanly but
aren't tabular.

The PaddleOCR model is a module-level singleton (lazy-initialised on first use)
to avoid the ~3-second startup cost on digital pages.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

from table_engine import config
from table_engine.models.table_data import ExtractedTable
from table_engine.utils.pdf_utils import render_page_image

# ── Column-edge voting tunables (OCR-specific) ────────────────────────────────
# OCR bboxes live in pixel space at OCR_RENDER_DPI (default 300). The
# tolerances below are in pixels and scale roughly linearly with DPI; the
# defaults are tuned for 300 DPI.
_OCR_COLUMN_X_TOLERANCE_PX = 20.0
_MIN_VOTES_FOR_COLUMN      = 3
_MIN_COLS_FOR_GRID         = 3

# Singleton — created on first OCR call.
_ocr_model: Any = None


def _get_ocr_model() -> Any:
    global _ocr_model
    if _ocr_model is None:
        try:
            from paddleocr import PaddleOCR  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "PaddleOCR is not installed. Run: pip install paddleocr paddlepaddle"
            ) from exc
        # PaddleOCR 3.x removed `show_log` AND changed the rejection
        # error from TypeError (2.x) to ValueError (3.x). Catch both.
        try:
            _ocr_model = PaddleOCR(
                use_angle_cls=config.OCR_USE_ANGLE_CLS,
                lang=config.OCR_LANGUAGE,
                show_log=False,
            )
        except (TypeError, ValueError):
            _ocr_model = PaddleOCR(
                use_angle_cls=config.OCR_USE_ANGLE_CLS,
                lang=config.OCR_LANGUAGE,
            )
    return _ocr_model


def extract_from_scanned_page(pdf_path: str, page_num: int) -> list[ExtractedTable]:
    """Extract tables from a scanned (image-only) page via OCR grid reconstruction.

    Args:
        pdf_path: Absolute path to the PDF file.
        page_num: 1-based page number.

    Returns:
        A list containing at most one ExtractedTable (the whole-page grid), or
        an empty list on failure.
    """
    tmp_path: str | None = None
    try:
        # page_num is 1-based; render_page_image wants 0-based index.
        tmp_path = render_page_image(pdf_path, page_num - 1, dpi=config.OCR_RENDER_DPI)

        ocr_model = _get_ocr_model()
        result = ocr_model.ocr(tmp_path, cls=config.OCR_USE_ANGLE_CLS)
    except Exception as exc:
        warnings.warn(f"[ocr] page {page_num}: OCR failed — {exc}")
        return []
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    blocks = _parse_ocr_result(result)
    if not blocks:
        return []

    rows_grouped = _cluster_rows(blocks, eps=config.OCR_ROW_CLUSTER_EPS)
    if not rows_grouped:
        return []

    # First try column-edge voting (handles borderless statements, wrapped
    # cells, and rows with missing cells). Falls back to the flat-grid
    # builder when no column structure emerges — e.g. on prose pages that
    # OCR'd cleanly but aren't tables.
    grid, avg_conf, col_count, method_note = _build_grid_with_columns(rows_grouped)
    if not grid:
        grid, avg_conf = _build_grid(rows_grouped)
        col_count = max((len(r) for r in grid), default=0)
        method_note = "y_cluster_x_sort"

    if not grid:
        return []

    confidence = min(config.METHOD_CONFIDENCE["ocr"], avg_conf)

    table = ExtractedTable(
        table_id=f"tbl_{page_num:03d}_00",
        page_number=page_num,
        title="",
        headers=[],
        rows=grid,
        units="",
        bbox=[0.0, 0.0, 0.0, 0.0],  # unknown without PDF coords
        confidence=confidence,
        extraction_method="ocr",
        metadata={
            "col_count":           col_count,
            "row_count":           len(grid),
            "avg_ocr_confidence":  round(avg_conf, 4),
            "ocr_grid_method":     method_note,
        },
    )
    return [table]


# ── Internal helpers ───────────────────────────────────────────────────────────

def _parse_ocr_result(result: Any) -> list[dict[str, Any]]:
    """Flatten PaddleOCR output into a list of {bbox, text, confidence} dicts."""
    blocks: list[dict[str, Any]] = []
    if not result or not result[0]:
        return blocks
    for line in result[0]:
        if not line:
            continue
        bbox_pts, (text, conf) = line
        # Compute centroid Y and X from the 4-point polygon.
        ys = [pt[1] for pt in bbox_pts]
        xs = [pt[0] for pt in bbox_pts]
        blocks.append({
            "text":       text.strip(),
            "confidence": float(conf),
            "y_center":   sum(ys) / len(ys),
            "x_center":   sum(xs) / len(xs),
            "bbox":       bbox_pts,
        })
    return blocks


def _cluster_rows(blocks: list[dict[str, Any]],
                  eps: float) -> list[list[dict[str, Any]]]:
    """Group blocks into rows by Y-centroid proximity (simple 1-D clustering)."""
    if not blocks:
        return []
    sorted_blocks = sorted(blocks, key=lambda b: b["y_center"])
    rows: list[list[dict[str, Any]]] = []
    current_row = [sorted_blocks[0]]

    for block in sorted_blocks[1:]:
        if abs(block["y_center"] - current_row[-1]["y_center"]) <= eps:
            current_row.append(block)
        else:
            rows.append(current_row)
            current_row = [block]
    rows.append(current_row)

    # Sort each row left-to-right by X centroid.
    for row in rows:
        row.sort(key=lambda b: b["x_center"])

    return rows


def _build_grid(rows: list[list[dict[str, Any]]]) -> tuple[list[list[str]], float]:
    """Convert clustered rows into a rectangular grid, computing avg confidence.

    Legacy flat-grid builder. Pads short rows with empty cells at the END,
    which collapses borderless tables where a missing cell appears in
    the middle of a row (the remaining cells all shift left). Kept as a
    fallback for prose-y pages where column voting finds no structure.

    Returns:
        (grid, avg_confidence) where grid is list[list[str]].
    """
    max_cols = max(len(row) for row in rows)
    grid: list[list[str]] = []
    confidences: list[float] = []

    for row in rows:
        cells = [b["text"] for b in row]
        confidences.extend(b["confidence"] for b in row)
        # Pad short rows.
        while len(cells) < max_cols:
            cells.append("")
        grid.append(cells)

    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return grid, avg_conf


# ── Column-edge voting grid builder (the layout-preserving path) ──────────────

def _block_x_left(b: dict[str, Any]) -> float:
    """Return the left edge x-coordinate of an OCR block's polygon."""
    try:
        return float(min(pt[0] for pt in b["bbox"]))
    except Exception:
        return float(b.get("x_center", 0.0))


def _detect_column_edges_ocr(rows: list[list[dict[str, Any]]]) -> list[float]:
    """Find vertical column edges by voting on left-edge x of OCR blocks.

    Each row contributes one vote per block at the block's left edge x.
    Buckets x-positions within ``_OCR_COLUMN_X_TOLERANCE_PX`` and keeps
    buckets that received votes from at least ``_MIN_VOTES_FOR_COLUMN``
    distinct rows. Returns the median x of each surviving bucket, sorted.
    This is the same algorithm used by the digital borderless extractor;
    matched here in pixel space.
    """
    points: list[tuple[float, int]] = []
    for ri, row in enumerate(rows):
        for b in row:
            points.append((_block_x_left(b), ri))
    if not points:
        return []
    points.sort(key=lambda p: p[0])

    buckets: list[dict[str, Any]] = []
    for x, ri in points:
        if buckets and (x - buckets[-1]["xs"][-1]) <= _OCR_COLUMN_X_TOLERANCE_PX:
            buckets[-1]["xs"].append(x)
            buckets[-1]["rows"].add(ri)
        else:
            buckets.append({"xs": [x], "rows": {ri}})

    edges: list[float] = []
    for b in buckets:
        if len(b["rows"]) >= _MIN_VOTES_FOR_COLUMN:
            xs = sorted(b["xs"])
            edges.append(xs[len(xs) // 2])
    return sorted(edges)


def _assign_blocks_to_columns(
    rows: list[list[dict[str, Any]]],
    edges: list[float],
) -> list[list[list[dict[str, Any]]]]:
    """For each row, slot each block into one of ``len(edges)`` columns by
    its left edge x. Returns ``[[ [block, ...] per column ] per row ]``.
    """
    n_cols = len(edges)
    boundaries = list(edges) + [float("inf")]
    out: list[list[list[dict[str, Any]]]] = []
    for row in rows:
        cells: list[list[dict[str, Any]]] = [[] for _ in range(n_cols)]
        for b in row:
            x = _block_x_left(b)
            col = -1
            for c in range(n_cols):
                # ``-_OCR_COLUMN_X_TOLERANCE_PX`` slack on the lower bound
                # lets a block whose left edge sits just shy of the bucket
                # median still snap to that column (text drift, narrow
                # OCR boxes for short numeric cells).
                if (boundaries[c] - _OCR_COLUMN_X_TOLERANCE_PX
                        <= x < boundaries[c + 1]):
                    col = c
                    break
            if col >= 0:
                cells[col].append(b)
        out.append(cells)
    return out


def _build_grid_with_columns(
    rows: list[list[dict[str, Any]]],
) -> tuple[list[list[str]], float, int, str]:
    """Build a grid using column-edge voting; reconstruct wrapped cells.

    Returns ``(grid, avg_confidence, col_count, method_note)``. If column
    voting fails (no edges meet the minimum vote count, or fewer than
    ``_MIN_COLS_FOR_GRID`` columns survive), returns ``([], 0.0, 0,
    "column_voting_no_structure")`` so the caller can fall back.
    """
    edges = _detect_column_edges_ocr(rows)
    if len(edges) < _MIN_COLS_FOR_GRID:
        return [], 0.0, 0, "column_voting_no_structure"

    columned = _assign_blocks_to_columns(rows, edges)

    grid: list[list[str]] = []
    confidences: list[float] = []
    for cells in columned:
        row_out: list[str] = []
        for col_blocks in cells:
            if not col_blocks:
                row_out.append("")
                continue
            # Preserve original visual order inside the cell (top-to-bottom,
            # then left-to-right) so wrapped lines join into one readable
            # string instead of being shuffled by text alphabetical order.
            col_blocks.sort(key=lambda b: (b.get("y_center", 0.0),
                                            _block_x_left(b)))
            joined = " ".join(b["text"] for b in col_blocks).strip()
            row_out.append(joined)
            confidences.extend(b["confidence"] for b in col_blocks)
        # Drop fully blank rows (gaps between sub-tables, page footers).
        if any(c for c in row_out):
            grid.append(row_out)

    if not grid:
        return [], 0.0, 0, "column_voting_no_structure"

    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return grid, avg_conf, len(edges), "column_voting"
