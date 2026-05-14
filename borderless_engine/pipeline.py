"""
6-step borderless-table reconstruction pipeline.

Step-by-step (matches the architecture spec)::

    1. detect table region        -> TableRegion(bbox, page, source)
    2. detect text boxes          -> word-level bboxes
    3. word-level OCR             -> (same step on scanned pages)
    4. row clustering             -> y-axis grouping
    5. column clustering          -> x-axis voting
    6. structured reconstruction  -> multi-line cell merge + headers + JSON

The pipeline NEVER uses spaces, tabs, OCR reading order, or plain-text
parsing. Everything is driven by bbox coordinates.

Three call surfaces:

  - ``BorderlessPipeline.reconstruct_region(pdf, page, bbox)``
        Caller already knows where the table is (e.g. from a
        DocLayout-YOLO region or a Table Transformer detection).
        Fastest path; one OCR call max.

  - ``BorderlessPipeline.reconstruct_page(pdf, page)``
        No region given. Runs an optional region detector (DocLayout-YOLO
        or PP-Structure when available, else falls back to whole-page
        reconstruction) and processes every detected TABLE region.

  - ``BorderlessPipeline.reconstruct_pdf(pdf, pages=None)``
        Batch wrapper over ``reconstruct_page`` with optional persistence
        to ``borderless_engine/output/``.

Detector plug-ins
─────────────────
The pipeline accepts an optional ``region_detector`` callable with
signature ``(pdf_path, page_number) -> list[(bbox, confidence)]``. The
package provides two: ``DocLayoutYOLOFinder`` and ``PPStructureFinder``,
both adapters around ``region_router.detectors``. Pass a list of
finders to try in order.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from borderless_engine import config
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
from borderless_engine.models import BorderlessTable, Cell
from borderless_engine.word_extractor import Word, extract_words


# ── Region descriptor + finder protocol ──────────────────────────────────────

@dataclass
class TableRegion:
    """One detected table region — produced by a finder or supplied externally."""
    bbox: list[float]
    page: int
    confidence: float = 0.5
    source: str = "external"


RegionFinder = Callable[[str, int], list[TableRegion]]


# ── Built-in finders (lazy, optional deps) ───────────────────────────────────

class DocLayoutYOLOFinder:
    """Wrap ``region_router.detectors.DocLayoutYOLODetector``.

    Filters its output to TABLE_BORDERED + TABLE_BORDERLESS regions
    (the YOLO class id 5 = table). Other class ids are ignored — this
    finder is single-purpose by design.
    """

    name = "doclayout_yolo"

    def __init__(self, **detector_kwargs: Any) -> None:
        from region_router.detectors import DocLayoutYOLODetector  # noqa: PLC0415
        self._d = DocLayoutYOLODetector(**detector_kwargs)

    def __call__(self, pdf_path: str, page_number: int) -> list[TableRegion]:
        from region_router.models import RegionType                # noqa: PLC0415
        regions = self._d.detect(pdf_path, page_number)
        out: list[TableRegion] = []
        for r in regions:
            if r.region_type in (RegionType.TABLE_BORDERED,
                                  RegionType.TABLE_BORDERLESS):
                out.append(TableRegion(
                    bbox=list(r.bbox), page=page_number,
                    confidence=float(r.confidence), source=self.name,
                ))
        return out


class PPStructureFinder:
    """Wrap ``region_router.detectors.PPStructureLayoutDetector``."""

    name = "pp_structure"

    def __init__(self, **detector_kwargs: Any) -> None:
        from region_router.detectors import PPStructureLayoutDetector  # noqa: PLC0415
        self._d = PPStructureLayoutDetector(**detector_kwargs)

    def __call__(self, pdf_path: str, page_number: int) -> list[TableRegion]:
        from region_router.models import RegionType                # noqa: PLC0415
        regions = self._d.detect(pdf_path, page_number)
        out: list[TableRegion] = []
        for r in regions:
            if r.region_type in (RegionType.TABLE_BORDERED,
                                  RegionType.TABLE_BORDERLESS):
                out.append(TableRegion(
                    bbox=list(r.bbox), page=page_number,
                    confidence=float(r.confidence), source=self.name,
                ))
        return out


# ── The pipeline ─────────────────────────────────────────────────────────────

class BorderlessPipeline:
    """Coordinate-aware borderless-table reconstruction."""

    def __init__(
        self,
        finders: Iterable[RegionFinder] | None = None,
        prefer_ocr: bool = False,
        output_dir: str | None = None,
        verbose: bool = False,
    ) -> None:
        self.finders     = list(finders or [])
        self.prefer_ocr  = prefer_ocr
        self.output_dir  = output_dir
        self.verbose     = verbose

    # ── Step 1+: region given by caller ──────────────────────────────────────

    def reconstruct_region(
        self,
        pdf_path: str,
        page_number: int,
        region_bbox: list[float],
        region_confidence: float = 0.5,
        region_source: str = "external",
    ) -> BorderlessTable | None:
        """Run steps 2-6 on a single region whose bbox is already known.

        Returns None when no usable table emerges (too few rows, too few
        columns, or no numeric cells).
        """
        t0 = time.perf_counter()
        words = extract_words(
            pdf_path, page_number, region_bbox, prefer_ocr=self.prefer_ocr,
        )
        if len(words) < config.MIN_VISUAL_ROWS:
            self._log(f"  region p.{page_number}: only {len(words)} words; "
                      f"skip")
            return None

        rows = cluster_rows(words, y_tol=config.ROW_Y_TOLERANCE_PT)
        if len(rows) < config.MIN_VISUAL_ROWS:
            self._log(f"  region p.{page_number}: only {len(rows)} visual "
                      f"rows; skip")
            return None

        edges = detect_column_edges(rows)
        if len(edges) < config.MIN_COLS_FOR_TABLE:
            self._log(f"  region p.{page_number}: {len(edges)} columns < "
                      f"{config.MIN_COLS_FOR_TABLE}; skip")
            return None

        grid = assign_to_columns(rows, edges)
        logical_grid, multi_line_cells = merge_multiline_rows(grid, rows)
        if len(logical_grid) < config.MIN_LOGICAL_ROWS:
            return None

        n_headers = detect_header_row_count(logical_grid)
        header_strings: list[str] = []
        if n_headers > 0:
            # Multi-row headers: join each column's header cells with a space.
            n_cols = len(edges)
            for c in range(n_cols):
                parts: list[str] = []
                for hr in range(n_headers):
                    if c < len(logical_grid[hr]):
                        t = cell_text(logical_grid[hr][c])
                        if t:
                            parts.append(t)
                header_strings.append(" ".join(parts).strip())

        data_rows_grid = logical_grid[n_headers:]
        if not _has_numeric_density(data_rows_grid):
            self._log(f"  region p.{page_number}: data rows lack numeric "
                      f"density; skip")
            return None

        # Build the canonical rows (string-only) and the diagnostic cells.
        canonical_rows: list[list[str]] = []
        cells: list[Cell] = []
        for ri, lrow in enumerate(data_rows_grid):
            row_strings: list[str] = []
            for ci, cell in enumerate(lrow):
                text = cell_text(cell)
                if len(text) > config.MAX_MERGED_CELL_CHARS:
                    text = text[:config.MAX_MERGED_CELL_CHARS] + " …"
                row_strings.append(text)
                if cell:
                    cells.append(Cell(
                        row=ri, col=ci,
                        bbox=cell_bbox(cell),
                        text=text,
                        is_header=False,
                        confidence=cell_confidence(cell),
                        word_count=len(cell),
                        line_count=_line_count(cell),
                    ))
            # Trim trailing empty cells but keep alignment with headers.
            canonical_rows.append(row_strings)

        # Also surface header cells in the diagnostic ``cells`` list.
        for ri in range(n_headers):
            for ci, cell in enumerate(logical_grid[ri]):
                if cell:
                    cells.append(Cell(
                        row=ri, col=ci,
                        bbox=cell_bbox(cell),
                        text=cell_text(cell),
                        is_header=True,
                        confidence=cell_confidence(cell),
                        word_count=len(cell),
                        line_count=_line_count(cell),
                    ))

        conf = _confidence(
            data_rows_grid, edges, multi_line_cells, words,
            region_confidence=region_confidence,
        )
        elapsed = time.perf_counter() - t0
        table = BorderlessTable(
            page=page_number,
            bbox=list(region_bbox),
            headers=header_strings,
            rows=canonical_rows,
            confidence=conf,
            source=("ocr" if (words and words[0].source == "ocr")
                    else "native"),
            column_edges=list(edges),
            row_anchors=[_row_y_center(r) for r in rows],
            cells=cells,
            n_visual_rows=len(rows),
            n_logical_rows=len(logical_grid),
            multi_line_cells=multi_line_cells,
        )
        self._log(
            f"  region p.{page_number}: {len(canonical_rows)} logical rows × "
            f"{len(edges)} cols, conf={conf:.2f}, "
            f"multi_line={multi_line_cells}, src={table.source} "
            f"[{elapsed:.2f}s]"
        )
        return table

    # ── Step 1: find regions on a page ───────────────────────────────────────

    def find_regions(self, pdf_path: str, page_number: int) -> list[TableRegion]:
        """Run every registered finder in order; stop on first hit.

        Returns an empty list when no finder is registered AND
        ``config.ENABLE_WHOLE_PAGE_FALLBACK`` is False.
        """
        for f in self.finders:
            try:
                regions = f(pdf_path, page_number)
            except Exception as exc:
                warnings.warn(
                    f"[borderless_engine] finder {getattr(f, 'name', f)} "
                    f"failed on page {page_number}: {exc}"
                )
                continue
            if regions:
                return regions
        if config.ENABLE_WHOLE_PAGE_FALLBACK:
            bbox = _page_bbox(pdf_path, page_number)
            if bbox is not None:
                return [TableRegion(bbox=bbox, page=page_number,
                                      confidence=0.3, source="whole_page")]
        return []

    # ── Page / PDF wrappers ──────────────────────────────────────────────────

    def reconstruct_page(
        self, pdf_path: str, page_number: int,
    ) -> list[BorderlessTable]:
        out: list[BorderlessTable] = []
        for region in self.find_regions(pdf_path, page_number):
            t = self.reconstruct_region(
                pdf_path, page_number, region.bbox,
                region_confidence=region.confidence,
                region_source=region.source,
            )
            if t is not None:
                out.append(t)
        return out

    def reconstruct_pdf(
        self,
        pdf_path: str,
        pages: list[int] | None = None,
        persist: bool = True,
    ) -> list[BorderlessTable]:
        if pages is None:
            try:
                import fitz  # noqa: PLC0415
                doc = fitz.open(pdf_path)
                pages = list(range(1, len(doc) + 1))
                doc.close()
            except Exception as exc:
                warnings.warn(f"[borderless_engine] cannot enumerate pages: {exc}")
                return []

        all_tables: list[BorderlessTable] = []
        for p in pages:
            tables = self.reconstruct_page(pdf_path, p)
            all_tables.extend(tables)

        if persist and (self.output_dir or config.DEFAULT_OUTPUT_DIR):
            self._persist(all_tables)
        return all_tables

    # ── Internal ─────────────────────────────────────────────────────────────

    def _persist(self, tables: list[BorderlessTable]) -> None:
        out_dir = self.output_dir or config.DEFAULT_OUTPUT_DIR
        json_dir = os.path.join(out_dir, "json")
        os.makedirs(json_dir, exist_ok=True)
        # Per-region file + a combined corpus index.
        seen_per_page: dict[int, int] = {}
        index: list[dict[str, Any]] = []
        for t in tables:
            seen_per_page[t.page] = seen_per_page.get(t.page, 0)
            fname = config.TABLE_FILE_FMT.format(
                page=t.page, region=seen_per_page[t.page],
            )
            seen_per_page[t.page] += 1
            try:
                with open(os.path.join(json_dir, fname), "w",
                          encoding="utf-8") as f:
                    json.dump(t.to_dict(), f, ensure_ascii=False, indent=2)
                index.append({
                    "page":       t.page,
                    "file":       fname,
                    "headers":    t.headers,
                    "n_rows":     len(t.rows),
                    "confidence": t.confidence,
                    "bbox":       t.bbox,
                    "source":     t.source,
                })
            except Exception as exc:
                warnings.warn(
                    f"[borderless_engine] write {fname} failed: {exc}"
                )
        try:
            with open(os.path.join(out_dir, "all_tables.json"), "w",
                      encoding="utf-8") as f:
                json.dump({
                    "table_count": len(tables),
                    "tables":      [t.to_canonical() for t in tables],
                }, f, ensure_ascii=False, indent=2)
            with open(os.path.join(out_dir, "_index.json"), "w",
                      encoding="utf-8") as f:
                json.dump({"tables": index}, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            warnings.warn(f"[borderless_engine] write index failed: {exc}")

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _has_numeric_density(
    data_grid: list[list[list[Word]]],
    min_per_row: int = config.MIN_NUMERIC_CELLS_PER_ROW,
) -> bool:
    if not data_grid:
        return False
    qualifying = 0
    for row in data_grid:
        n = sum(1 for cell in row if is_numeric_cell(cell_text(cell)))
        if n >= min_per_row:
            qualifying += 1
    return qualifying >= max(1, len(data_grid) // 2)


def _confidence(
    data_grid: list[list[list[Word]]],
    edges: list[float],
    multi_line_cells: int,
    words: list[Word],
    region_confidence: float,
) -> float:
    """Heuristic confidence in [0, 1].

    Inputs:
      - column count (more columns → more structure)
      - row count (more rows → more evidence the structure repeats)
      - numeric density (table-like)
      - OCR confidence (if applicable)
      - region detector's own confidence
    """
    n_rows = len(data_grid)
    n_cols = len(edges)
    if n_rows == 0 or n_cols == 0:
        return 0.0

    # Numeric density across data rows.
    total_cells = sum(len(row) for row in data_grid)
    numeric_cells = sum(
        1 for row in data_grid for cell in row
        if is_numeric_cell(cell_text(cell))
    )
    num_density = numeric_cells / total_cells if total_cells else 0.0

    # OCR confidence (1.0 for native).
    ocr_conf = (sum(w.confidence for w in words) / len(words)) if words else 1.0

    # Size factor — saturates around 5 rows × 3 cols.
    size_factor = min(1.0, n_rows / 5.0) * min(1.0, n_cols / 3.0)

    base = (
        0.40 * size_factor +
        0.30 * num_density +
        0.20 * ocr_conf +
        0.10 * max(0.0, min(1.0, region_confidence))
    )
    # Multi-line cells are a soft good signal — they imply we successfully
    # reconstructed wrapped cells instead of treating them as separate
    # rows. Cap the bonus to avoid over-credit.
    bonus = min(0.05, multi_line_cells * 0.005)
    return min(1.0, max(0.0, base + bonus))


def _row_y_center(row: list[Word]) -> float:
    if not row:
        return 0.0
    return sum(((w.bbox[1] + w.bbox[3]) / 2.0) for w in row) / len(row)


def _line_count(cell: list[Word]) -> int:
    """How many distinct visual lines this cell's words sit on."""
    if not cell:
        return 0
    centres = sorted((w.bbox[1] + w.bbox[3]) / 2.0 for w in cell)
    n = 1
    for i in range(1, len(centres)):
        if abs(centres[i] - centres[i - 1]) > config.ROW_Y_TOLERANCE_PT:
            n += 1
    return n


def _page_bbox(pdf_path: str, page_number: int) -> list[float] | None:
    try:
        import fitz  # noqa: PLC0415
        doc = fitz.open(pdf_path)
        try:
            if not (0 <= page_number - 1 < len(doc)):
                return None
            r = doc[page_number - 1].rect
            return [0.0, 0.0, float(r.width), float(r.height)]
        finally:
            doc.close()
    except Exception:
        return None


__all__ = [
    "TableRegion",
    "RegionFinder",
    "DocLayoutYOLOFinder",
    "PPStructureFinder",
    "BorderlessPipeline",
]
