"""
TableEngine — main orchestrator for Step 7: Table Intelligence Engine.

Per-page pipeline
─────────────────
1. Check if page is scanned:
   YES → OCR extractor
   NO  →
     a. Camelot lattice
     b. Camelot stream (only when lattice finds < 1 table)
     c. pdfplumber (enhanced, two strategies)
     d. Deduplicate by bbox IoU

2. For each table:
   a. Detect title (text block above table bbox)
   b. Detect units (from title + headers)
   c. Detect headers (multi-row / sub-header merging)
   d. Clean cell values
   e. Validate (structural checks + confidence adjustment)
   f. Semantic-tag columns
   g. Extract keywords
   h. Assign sequential table_id

3. Persist each table to JSON.
4. Return all tables.

Error isolation: each page is wrapped in try/except so one bad page never
aborts a 500-page document.
"""

from __future__ import annotations

import os
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import fitz  # PyMuPDF

from table_engine import config
from table_engine.extractors.borderless_engine_extractor import (
    extract_with_borderless_engine,
)
from table_engine.extractors.borderless_extractor import extract_borderless
from table_engine.extractors.camelot_extractor import extract_lattice, extract_stream
from table_engine.extractors.plumber_extractor import extract_with_plumber
from table_engine.models.table_data import ExtractedTable, compute_rows_keyed
from table_engine.processors.cells_builder import build_cells
from table_engine.processors.cleaner import clean_table
from table_engine.processors.header_detector import detect_headers
from table_engine.processors.hierarchy_tagger import tag_hierarchy
from table_engine.processors.semantic_tagger import extract_keywords, tag_table, tag_view
from table_engine.processors.validator import validate_table
from table_engine.utils.deduplicator import deduplicate
from table_engine.utils.file_io import ensure_dirs, save_combined_json, save_table_json
from table_engine.utils.pdf_utils import (
    detect_table_title,
    detect_units,
)


class TableEngine:
    """Extract, clean, validate, and annotate tables from a PDF document."""

    def extract(
        self,
        pdf_path: str,
        pages: list[int] | None = None,
        output_dir: str = "table_engine/output",
        verbose: bool = False,
    ) -> list[ExtractedTable]:
        """Run the full table extraction pipeline.

        Args:
            pdf_path:   Absolute (or relative) path to the source PDF.
            pages:      1-based page numbers to process. None = all pages.
            output_dir: Directory for JSON output. Created if needed.
            verbose:    Print per-page progress to stdout.

        Returns:
            All successfully extracted and processed ExtractedTable objects.
        """
        json_dir, _ = ensure_dirs(output_dir)
        doc = fitz.open(pdf_path)
        total_pages = len(doc)

        if pages is None:
            pages = list(range(1, total_pages + 1))
        else:
            pages = [p for p in pages if 1 <= p <= total_pages]

        if verbose:
            print(f"[TableEngine] {pdf_path} — {len(pages)} page(s) to process")

        # Close the shared fitz.Document — each worker opens its own
        # because PyMuPDF Document objects are not thread-safe. The
        # filesystem-level read is fine concurrent.
        doc.close()

        # Bound concurrency.
        #
        # IMPORTANT: max_workers MUST be 1 by default.
        #
        # The original comment claimed "Camelot spawns Ghostscript
        # subprocesses, work is I/O bound, threads are appropriate."
        # That's only true when camelot is configured to use its
        # ``ghostscript`` backend (which spawns out-of-process gs.exe).
        # In the venv we actually ship with, camelot 1.x defaults to
        # the **pdfium** backend (``camelot/backends/pdfium_backend.py``),
        # which uses ``pypdfium2`` — and pypdfium2 IS NOT
        # thread-safe. Concurrent ``page.render()`` calls from N
        # workers corrupt the shared pdfium state and Windows kills
        # the subprocess with STATUS_HEAP_CORRUPTION (0xC0000374),
        # visible in ``logs/_jobs/*.log`` as a faulthandler trace
        # with multiple threads stuck inside
        # ``camelot.backends.pdfium_backend.convert``.
        #
        # Setting max_workers=1 eliminates the race entirely at the
        # cost of ~3x slower table extraction. On the reference
        # 327-page Sun Pharma PDF that's ~15 min vs ~5 min — still
        # well under the vision-stage cost.
        #
        # If you have Ghostscript installed system-wide AND camelot
        # is configured to use it (``backend='ghostscript'`` in
        # ``camelot_extractor.extract_lattice``), you can raise this
        # back to 4. Override via env var if you've verified that
        # camelot won't use pdfium on your machine.
        max_workers = int(os.environ.get("TABLE_ENGINE_MAX_WORKERS", "1"))
        max_workers = max(1, max_workers)

        # Per-page extraction runs in parallel; cell saving + sequential
        # table_id assignment happens on the main thread to keep IDs stable
        # and avoid contended writes.
        results: dict[int, list[ExtractedTable]] = {}
        futures = {}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for page_num in pages:
                futures[pool.submit(
                    self._process_page_threadsafe,
                    pdf_path, page_num, verbose,
                )] = page_num
            for fut in as_completed(futures):
                page_num = futures[fut]
                try:
                    results[page_num] = fut.result()
                except Exception as exc:
                    warnings.warn(f"[TableEngine] page {page_num} failed: {exc}")
                    results[page_num] = []

        # Stitch into the original page order so IDs are stable across runs.
        # The per-page success log already printed from inside the worker.
        all_tables: list[ExtractedTable] = []
        global_idx = 0
        for page_num in pages:
            page_tables = results.get(page_num, [])
            for table in page_tables:
                table.table_id = f"tbl_{page_num:03d}_{global_idx:03d}"
                global_idx += 1
                save_table_json(table, json_dir)
                all_tables.append(table)

        save_combined_json(all_tables, json_dir)

        if verbose:
            print(f"[TableEngine] Done — {len(all_tables)} table(s) total → {json_dir}/")

        return all_tables

    # ── Private helpers ────────────────────────────────────────────────────────

    def _process_page_threadsafe(
        self,
        pdf_path: str,
        page_num: int,
        verbose: bool,
    ) -> list[ExtractedTable]:
        """Thread-safe wrapper: open a fresh fitz.Document per call.

        PyMuPDF's ``Document`` is not safe for concurrent use across
        threads (the C handle is shared mutable state). Each worker
        opens its own; this is cheap because the page table lookup is
        memory-mapped, not a re-read of the file.

        The success log (``page NNNN: N table(s) found``) prints from
        inside the worker so the user sees progress inline with the
        rejection messages already emitted by ``_process_page``,
        instead of all successes flooding in at the end of the stage.
        """
        local_doc = fitz.open(pdf_path)
        try:
            tables = self._process_page(
                doc=local_doc, pdf_path=pdf_path,
                page_num=page_num, verbose=verbose,
            )
            if verbose and tables:
                print(f"  page {page_num:04d}: {len(tables)} table(s) found")
            return tables
        finally:
            local_doc.close()

    def _process_page(
        self,
        doc: fitz.Document,
        pdf_path: str,
        page_num: int,
        verbose: bool,
    ) -> list[ExtractedTable]:
        """Run extraction + processing pipeline for a single page."""
        fitz_page = doc[page_num - 1]  # 0-based

        # ── Extraction ────────────────────────────────────────────────────────
        # OCR removed — sparse pages just yield no tables and we move on.
        raw_tables = self._extract_digital(pdf_path, page_num, verbose)

        if not raw_tables:
            return []

        # ── Deduplication ─────────────────────────────────────────────────────
        tables = deduplicate(raw_tables)

        # ── Per-table processing ───────────────────────────────────────────────
        processed: list[ExtractedTable] = []
        for local_idx, table in enumerate(tables):
            try:
                table = self._enrich_table(table, fitz_page, local_idx)
                v = validate_table(table)
                if not v.is_valid:
                    if verbose:
                        print(f"    table {local_idx}: invalid — {v.issues}")
                    continue
                processed.append(table)
            except Exception as exc:
                warnings.warn(
                    f"[TableEngine] page {page_num} table {local_idx}: "
                    f"processing failed — {exc}"
                )

        return processed

    def _extract_digital(
        self, pdf_path: str, page_num: int, verbose: bool
    ) -> list[ExtractedTable]:
        """Run the camelot → stream → plumber extraction cascade."""
        tables: list[ExtractedTable] = []

        # 1. Camelot lattice (bordered tables — highest confidence).
        try:
            lattice = extract_lattice(pdf_path, [page_num])
            tables.extend(lattice)
        except Exception as exc:
            warnings.warn(f"[camelot lattice] page {page_num}: {exc}")
            lattice = []

        # 2. Camelot stream — only when lattice found nothing.
        if not lattice:
            try:
                stream = extract_stream(pdf_path, [page_num])
                tables.extend(stream)
            except Exception as exc:
                warnings.warn(f"[camelot stream] page {page_num}: {exc}")

        # 3. pdfplumber — always run as additional source.
        try:
            plumber = extract_with_plumber(pdf_path, [page_num])
            tables.extend(plumber)
        except Exception as exc:
            warnings.warn(f"[plumber] page {page_num}: {exc}")

        # 4. Coordinate-aware borderless reconstruction — only when the
        # ruled-table extractors above found nothing. This is the
        # ``borderless_engine`` package: word-bbox row/column clustering
        # with multi-line cell merging and header detection. Strictly
        # better than the legacy borderless_extractor for borderless
        # statements, P&L tables, KPI breakdowns. See
        # ``borderless_engine/README.md`` for the algorithm.
        if not tables:
            try:
                from_engine = extract_with_borderless_engine(
                    pdf_path, [page_num],
                )
                if from_engine and verbose:
                    print(f"  page {page_num:04d}: borderless_engine "
                          f"reconstructed {len(from_engine)} table(s)")
                tables.extend(from_engine)
            except Exception as exc:
                warnings.warn(
                    f"[borderless_engine] page {page_num}: {exc}"
                )

        # 5. Legacy borderless_extractor safety net — only if BOTH the
        # ruled extractors AND the coordinate-aware engine declined.
        # The legacy extractor has different / simpler thresholds and
        # occasionally catches sparse tables the new engine rejects.
        if not tables:
            try:
                borderless = extract_borderless(pdf_path, [page_num])
                if borderless and verbose:
                    print(f"  page {page_num:04d}: legacy borderless "
                          f"fallback reconstructed {len(borderless)} "
                          f"table(s)")
                tables.extend(borderless)
            except Exception as exc:
                warnings.warn(f"[borderless legacy] page {page_num}: {exc}")

        return tables

    def _enrich_table(
        self,
        table: ExtractedTable,
        fitz_page: fitz.Page,
        local_idx: int,
    ) -> ExtractedTable:
        """Apply title detection, header detection, cleaning, and tagging."""
        # Title.
        if table.bbox and any(v != 0 for v in table.bbox):
            table.title = detect_table_title(fitz_page, table.bbox)

        # Headers: run detect_headers on raw rows (before cleaning).
        if table.rows:
            headers, data_rows = detect_headers(table.rows)
            table.headers = headers
            table.rows = data_rows

        # Units.
        header_text = " ".join(table.headers)
        table.units = detect_units(table.title, header_text)

        # Clean cell values.
        table = clean_table(table)

        # Structured row/column key-value facts — primary representation
        # consumed by the QA serializer.
        table.cells = build_cells(table)

        # Header-keyed row view — fallback rendering when ``cells`` is empty
        # (which happens on tables that bypass ``cells_builder``, e.g.
        # camelot-only paths in older fixtures). Always derivable from the
        # final cleaned ``headers`` + ``rows``.
        table.rows_keyed = compute_rows_keyed(table.headers, table.rows)

        # Semantic tagging + keywords.
        tag_table(table)
        # Sector-aware extras: hierarchical row metadata + standalone /
        # consolidated view detection. Both run after cleaning so the row
        # labels and title are in their final shape.
        tag_hierarchy(table)
        tag_view(table)
        extract_keywords(table)

        # Metadata completions.
        table.metadata.setdefault("col_count", len(table.headers))
        table.metadata["row_count"] = len(table.rows)
        table.metadata["has_merged_cells"] = False  # camelot can detect this later

        return table
