"""
PDFParser — the main orchestrator for the PDF Parser Engine.

Workflow per page
─────────────────
1.  detect_pdf_type() on the whole document (once).
2.  Open the same file with both fitz (PyMuPDF) and pdfplumber.
3.  For each page:
      a. extract_layout()      → layout dict + LayoutBlocks
      b. detect_headings()     → list[Heading]
      c. extract_text()        → raw_text  (PyMuPDF only — no OCR fallback)
      d. extract_images()      → list[ImageData]
      e. extract_tables()      → list[TableData]
      f. Assemble PageData, save per-page JSON.
4.  Save combined all_pages.json.
5.  Return list[PageData].

Error isolation: a per-page try/except logs the error into
metadata["parse_error"] and continues to the next page so that a single
corrupt page does not abort a 500-page document.
"""

from __future__ import annotations

import os
import time
import traceback
import warnings

import fitz       # PyMuPDF
import pdfplumber

from pdf_parser import config
from pdf_parser.extractors.bullet_extractor import extract_bullets
from pdf_parser.extractors.image_extractor import extract_images
from pdf_parser.extractors.layout_extractor import detect_headings, extract_layout
from pdf_parser.extractors.metadata_extractor import (
    extract_metadata_fields,
    extract_metadata_from_blocks,
)
from pdf_parser.extractors.table_extractor import extract_tables
from pdf_parser.extractors.text_extractor import extract_text
from pdf_parser.page_classifier import (
    classify_pdf_pages,
    save_classification,
    summarize_classification,
)
from pdf_parser.models.page_data import PageData
from pdf_parser.utils.file_io import ensure_dirs, save_combined_json, save_page_json
from pdf_parser.utils.pdf_detector import detect_pdf_type
from pdf_parser.utils.progress import make_progress_bar
from pdf_parser.utils.glyph_fixer import fix_rupee_glyphs
from pdf_parser.utils.text_normalizer import normalize_paragraphs


class PDFParser:
    """Parse a PDF file into a list of structured PageData objects."""

    def parse(
        self,
        pdf_path: str,
        output_dir: str = "output",
        verbose: bool = False,
        classify: bool = True,
        filter_non_text_images: bool | None = None,
        extract_embedded_images: bool = True,
        enable_ocr: bool = True,
    ) -> list[PageData]:
        """Parse every page of *pdf_path* and return the results.

        Args:
            pdf_path:               Path to the input PDF file.
            output_dir:             Root directory for JSON and image outputs.
            verbose:                Print per-page stats when True.
            classify:               Run the fast page classifier before per-page
                                    extraction and persist
                                    ``_classification.json`` so downstream
                                    stages can skip pages that don't need them.
                                    Default ON.
            filter_non_text_images: When True, drop logos / photos / signatures
                                    / decorative graphics from the saved image
                                    set. ``None`` follows
                                    :data:`config.FILTER_NON_TEXT_IMAGES`.

        Returns:
            Ordered list of PageData (one per page).
        """
        if not os.path.isfile(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path!r}")

        # Stash for the new OCR path — _ocr_scanned_page reads it to render
        # via pypdfium2 / fitz at the router-chosen DPI.
        self._current_pdf_path = pdf_path
        self._last_ocr_result: dict | None = None

        images_dir, json_dir = ensure_dirs(output_dir)

        # ── 1. Detect document type ────────────────────────────────────────────
        doc_info = detect_pdf_type(pdf_path)
        total_pages: int = doc_info["total_pages"]
        doc_type: str = doc_info["type"]

        if verbose:
            print(
                f"\n[PDFParser] '{os.path.basename(pdf_path)}' — "
                f"{total_pages} pages  |  type: {doc_type}  |  "
                f"avg chars/page: {doc_info['avg_chars_per_page']}"
            )

        # ── 1b. Fast page classification (no LLM, no OCR, no vision) ──────────
        classification_map: dict[int, dict] = {}
        if classify:
            t0 = time.perf_counter()
            classifications = classify_pdf_pages(pdf_path)
            if classifications:
                save_classification(output_dir, classifications)
                classification_map = {c.page_number: c.to_dict() for c in classifications}
                if verbose:
                    summary = summarize_classification(classifications)
                    print(f"[PDFParser] Classified {len(classifications)} pages in "
                          f"{time.perf_counter() - t0:.1f}s → {summary}")

        all_pages: list[PageData] = []

        # ── 2. Open both readers ───────────────────────────────────────────────
        fitz_doc = fitz.open(pdf_path)
        plumber_doc = pdfplumber.open(pdf_path)

        progress = make_progress_bar(total=total_pages, desc="Parsing pages")

        try:
            for page_idx in range(total_pages):
                page_num = page_idx + 1  # 1-based for display and filenames
                page_data = self._parse_page(
                    fitz_doc=fitz_doc,
                    plumber_doc=plumber_doc,
                    page_idx=page_idx,
                    page_num=page_num,
                    doc_type=doc_type,
                    images_dir=images_dir,
                    json_dir=json_dir,
                    verbose=verbose,
                    classification=classification_map.get(page_num),
                    filter_non_text_images=filter_non_text_images,
                    extract_embedded_images=extract_embedded_images,
                    enable_ocr=enable_ocr,
                )
                all_pages.append(page_data)
                progress.update(1)
        finally:
            progress.close()
            fitz_doc.close()
            plumber_doc.close()

        # ── 3b. Strip running headers/footers across the whole document ─────
        # Detected by looking for short lines that recur on the top/bottom of
        # ≥30% of pages. Drops them from every page's raw_text BEFORE persisting
        # so node summaries, the page scanner, and the QA evidence assembler
        # never see boilerplate like "55 Annual Report 2020-21".
        try:
            from lib.header_footer import detect_running_lines, strip_running_lines  # noqa: PLC0415
            banned = detect_running_lines(p.raw_text for p in all_pages)
            if banned and verbose:
                print(f"[PDFParser] Stripping {len(banned)} running header/footer "
                      f"line(s) across the document")
            if banned:
                for p in all_pages:
                    p.raw_text = strip_running_lines(p.raw_text, banned)
                # Re-save per-page JSONs with the cleaned text.
                for p in all_pages:
                    save_page_json(p, json_dir)
        except Exception as exc:
            warnings.warn(f"[PDFParser] header/footer stripping failed: {exc}")

        # ── 4. Save combined JSON ──────────────────────────────────────────────
        combined_path = save_combined_json(all_pages, json_dir)
        if verbose:
            print(f"\n[PDFParser] Combined JSON saved → {combined_path}")

        return all_pages

    # ── Private helpers ────────────────────────────────────────────────────────

    def _parse_page(
        self,
        fitz_doc: fitz.Document,
        plumber_doc: pdfplumber.PDF,
        page_idx: int,
        page_num: int,
        doc_type: str,
        images_dir: str,
        json_dir: str,
        verbose: bool,
        classification: dict | None = None,
        filter_non_text_images: bool | None = None,
        extract_embedded_images: bool = True,
        enable_ocr: bool = True,
    ) -> PageData:
        """Parse one page, returning a PageData even if extraction partially fails."""
        fitz_page = fitz_doc.load_page(page_idx)
        plumber_page = plumber_doc.pages[page_idx]
        page_rect = fitz_page.rect

        metadata: dict = {
            "char_count": 0,
            "ocr_used": False,
            "rotation": fitz_page.rotation,
            "page_width": page_rect.width,
            "page_height": page_rect.height,
        }
        if classification:
            metadata["classification"] = classification

        try:
            # ── a. Layout ──────────────────────────────────────────────────────
            layout = extract_layout(fitz_page)

            # ── b. Headings ────────────────────────────────────────────────────
            headings = detect_headings(layout)

            # ── c. Text (PyMuPDF first; PaddleOCR fallback for scanned pages) ──
            raw_text = extract_text(fitz_page)
            # Phase 2: rebuild multi-column reading order so two- and
            # three-column reports don't interleave columns. Single-column
            # pages short-circuit inside reconstruct_reading_order, so
            # this is a no-op for the common case.
            if config.READING_ORDER_RECONSTRUCT \
                    and int(layout.get("column_count", 1) or 1) > 1:
                from pdf_parser.extractors.reading_order import (  # noqa: PLC0415
                    flatten_to_text, reconstruct_reading_order,
                )
                ordered_blocks = reconstruct_reading_order(layout)
                if ordered_blocks:
                    rebuilt = flatten_to_text(ordered_blocks)
                    if rebuilt.strip():
                        raw_text = rebuilt
                        metadata["reading_order_rebuilt"] = True
            # Merge column-wrap line breaks so paragraphs stay coherent
            # ("I am happy to report that we\nhad a good year" -> single line).
            # The bullet extractor below sees joined paragraphs but still
            # detects bullet markers because the normaliser preserves them.
            raw_text = normalize_paragraphs(raw_text)
            # Repair the J→₹ glyph artifact in MS-Word-generated PDFs so
            # downstream KPI extraction sees real currency tokens.
            raw_text = fix_rupee_glyphs(raw_text)
            char_count = len(raw_text.strip())

            metadata["char_count"] = char_count
            metadata["ocr_used"] = False

            # OCR fallback for scanned / image-only pages: when the classifier
            # flagged ``needs_ocr`` AND PyMuPDF returned almost no text, render
            # the page bitmap and run PaddleOCR (already a vision_engine dep).
            # Gated on ``enable_ocr`` so the existing text-only test fixtures
            # keep their previous behaviour by passing ``enable_ocr=False``.
            if enable_ocr and classification \
                    and classification.get("needs_ocr") and char_count < 50:
                # Hand the per-page classification to the new router-driven
                # OCR path so it picks the right engine + DPI + preprocessing.
                self._current_classification = classification
                ocr_text = self._ocr_scanned_page(fitz_page, page_num, images_dir, verbose)
                if ocr_text and len(ocr_text.strip()) > char_count:
                    raw_text = fix_rupee_glyphs(normalize_paragraphs(ocr_text))
                    char_count = len(raw_text.strip())
                    metadata["char_count"] = char_count
                    metadata["ocr_used"] = True
                # Persist the structured OCR record (engine, DPI, pipeline,
                # quality signals, mean confidence) regardless of fallback.
                if getattr(self, "_last_ocr_result", None):
                    metadata["ocr"] = self._last_ocr_result

            # ── d. Images ──────────────────────────────────────────────────────
            # When extract_embedded_images is False the parser skips this stage
            # entirely — no PIL decode, no PNG save, no OCR-based filter, no
            # CPU pegging. Charts still get analyzed downstream because
            # vision_engine renders whole PDF pages on its own and feeds llava
            # directly; it does not consume these saved files.
            if extract_embedded_images:
                images = extract_images(
                    fitz_page, fitz_doc, page_num, images_dir,
                    filter_non_text=filter_non_text_images,
                )
            else:
                images = []

            # ── d2. Per-region OCR for mixed pages (Phase 2) ──────────────────
            # Pull fine-grained label text out of embedded charts/diagrams.
            # Stored separately on metadata.regional_ocr so downstream code
            # can opt in without double-counting digital text already in
            # raw_text. Only fires for pages classified as "mixed" with
            # extracted images, and only when explicitly enabled in config.
            if (config.OCR_REGIONAL_FOR_MIXED
                    and classification
                    and classification.get("type") == "mixed"
                    and images):
                regional = self._regional_ocr_on_images(images, verbose, page_num)
                if regional:
                    metadata["regional_ocr"] = regional

            # ── e. Tables ──────────────────────────────────────────────────────
            # Gate pdfplumber table extraction on the fast classifier.
            # pdfplumber.extract_tables on a text-only page still walks the
            # full character grid (~150-400 ms/page). Across a 290-page
            # PDF that's 1-2 minutes burned re-confirming "no table here."
            # Only run when the classifier hasn't ruled tables out, OR when
            # no classifier ran at all (back-compat).
            cls_needs_tables = True
            if classification:
                cls_needs_tables = bool(classification.get(
                    "needs_table_extraction", True
                ))
            if cls_needs_tables:
                tables = extract_tables(plumber_page, page_num)
            else:
                tables = []

            # ── e2. Structured metadata (CIN, GSTIN, Scrip Code, Email …) ─────
            # Run on layout blocks first (label/value pairs survive per-block
            # context), then merge in any matches from the flattened raw_text.
            fields = extract_metadata_from_blocks(layout.get("blocks", []))
            for k, v in extract_metadata_fields(raw_text).items():
                fields.setdefault(k, v)
            if fields:
                metadata["fields"] = fields

        except Exception:
            err_trace = traceback.format_exc()
            warnings.warn(f"Page {page_num}: unexpected error — storing partial data.\n{err_trace}")
            metadata["parse_error"] = err_trace
            layout = {}
            headings = []
            raw_text = ""
            images = []
            tables = []

        if verbose:
            print(
                f"  page {page_num:>4} | chars: {metadata['char_count']:>6} | "
                f"headings: {len(headings):>3} | tables: {len(tables):>2} | "
                f"images: {len(images):>2}"
            )

        # Serialise layout blocks for JSON (LayoutBlock → dict).
        layout_serialisable = dict(layout)
        if "blocks" in layout_serialisable:
            from pdf_parser.models.page_data import LayoutBlock  # local to avoid circular
            layout_serialisable["blocks"] = [
                b.to_dict() if isinstance(b, LayoutBlock) else b
                for b in layout_serialisable["blocks"]
            ]

        # Bullet lists — detected from raw_text after running-header strip.
        # Stored on the page so the QA engine can quote individual points
        # and the table extractors can stop fighting bulleted prose.
        try:
            bullets = extract_bullets(raw_text)
        except Exception as exc:
            warnings.warn(f"Page {page_num}: bullet extraction failed — {exc}")
            bullets = []

        page_data = PageData(
            page_number=page_num,
            raw_text=raw_text,
            headings=headings,
            tables=tables,
            images=images,
            bullets=bullets,
            layout=layout_serialisable,
            metadata=metadata,
        )

        # ── f. Save per-page JSON ──────────────────────────────────────────────
        save_page_json(page_data, json_dir)

        return page_data

    def _ocr_scanned_page(
        self,
        fitz_page: fitz.Page,
        page_num: int,
        images_dir: str,
        verbose: bool,
    ) -> str:
        """OCR fallback for pages the classifier flagged ``needs_ocr``.

        Phase 1 routing path:
          1. Decide ``OCRPlan`` from the classifier + (optionally) a quick
             quality probe. Different DPI / preprocessing for clean vs
             low-quality scans.
          2. Render via pypdfium2 if available (faster), fitz otherwise.
          3. Apply OpenCV preprocessing (CLAHE / deskew / denoise / etc).
          4. Route to PaddleOCR (always available) or Surya
             (when installed and quality is poor).
          5. Cache the structured result on ``self._last_ocr_result`` so
             ``parse_pdf`` can fold the per-block confidences and the
             chosen engine into ``metadata.ocr``.

        Returns the recovered text (or "" on any failure). Engine, DPI,
        preprocessing pipeline, and per-line confidences are exposed via
        ``self._last_ocr_result``.
        """
        # Reset structured result so callers see a fresh record per page.
        self._last_ocr_result: dict | None = None

        try:
            # Lazy imports — keep the OpenCV / pypdfium2 / numpy footprint
            # out of digital-only PDF runs that never call this method.
            from pdf_parser.utils.image_preproc import (  # noqa: PLC0415
                apply_pipeline, assess_quality,
            )
            from pdf_parser.utils.renderer import render_page  # noqa: PLC0415
            from pdf_parser.extractors.ocr_router import (  # noqa: PLC0415
                OCRResult, plan_for_classification, plan_to_pipeline_name,
            )
            from pdf_parser.extractors.ocr_extractor import (  # noqa: PLC0415
                run_paddleocr,
            )
            from pdf_parser.extractors import surya_ocr  # noqa: PLC0415
            from pdf_parser import config as pp_config  # noqa: PLC0415
        except ImportError as exc:
            warnings.warn(
                f"[PDFParser] OCR pipeline unavailable: {exc}. "
                "Run: pip install -r pdf_parser/requirements.txt"
            )
            return ""

        # Reconstruct a PageClassification-ish object from the metadata
        # we already attached upstream — avoid re-running the classifier.
        pc_dict = self._current_classification or {}
        class _PC:
            type      = pc_dict.get("type", "scanned")
            needs_ocr = bool(pc_dict.get("needs_ocr", True))
        plan = plan_for_classification(_PC, quality=None)
        if plan.engine == "skip":
            return ""

        try:
            rendered = render_page(
                self._current_pdf_path, page_num,
                dpi=plan.dpi, backend=pp_config.RENDER_BACKEND,
            )
        except Exception as exc:
            warnings.warn(
                f"[PDFParser] page {page_num}: render failed at "
                f"{plan.dpi} DPI ({type(exc).__name__}: {exc})"
            )
            return ""

        quality = assess_quality(rendered.image)
        # Re-plan now that we have a real quality reading.
        plan = plan_for_classification(_PC, quality=quality)

        try:
            preprocessed = apply_pipeline(rendered.image, plan.preprocessing_steps)
        except Exception as exc:
            warnings.warn(
                f"[PDFParser] page {page_num}: preprocessing failed "
                f"({type(exc).__name__}: {exc}) — using raw render"
            )
            preprocessed = rendered.image

        if plan.engine == "surya" and surya_ocr.is_available():
            raw = surya_ocr.run_surya(preprocessed)
            if not raw.get("text"):
                # Surya returned nothing — fall back to PaddleOCR.
                raw = run_paddleocr(preprocessed)
        else:
            raw = run_paddleocr(preprocessed)

        result = OCRResult(
            text=raw.get("text", ""),
            confidence=raw.get("confidence", 0.0),
            ocr_engine=raw.get("ocr_engine", "paddleocr"),
            blocks=raw.get("blocks", []),
            quality=quality.to_dict(),
            dpi=plan.dpi,
            pipeline=list(plan.preprocessing_steps),
        )
        self._last_ocr_result = result.to_dict()

        if verbose and result.text.strip():
            print(
                f"[PDFParser] page {page_num}: {result.ocr_engine} "
                f"@ {plan.dpi} DPI ({plan_to_pipeline_name(plan)}) → "
                f"{len(result.text.strip())} chars, "
                f"conf={result.confidence:.2f}, blocks={len(result.blocks)}"
            )
        return result.text

    def _regional_ocr_on_images(
        self,
        images: list,
        verbose: bool,
        page_num: int,
    ) -> list[dict]:
        """Run OCR on each saved embedded image and return per-image results.

        Used on ``mixed`` pages where digital text is already extracted
        but charts / diagrams have valuable label text the digital
        extractor missed. Skips images smaller than
        ``REGIONAL_OCR_MIN_DIM_PX`` on either side. Each result holds
        the structured shape from ``run_paddleocr``, plus the source
        image's filename for cross-reference.
        """
        try:
            from pdf_parser.extractors.ocr_extractor import run_paddleocr  # noqa: PLC0415
            from pdf_parser import config as pp_config  # noqa: PLC0415
        except ImportError as exc:
            warnings.warn(f"[PDFParser] regional OCR unavailable: {exc}")
            return []

        results: list[dict] = []
        min_dim = int(getattr(pp_config, "REGIONAL_OCR_MIN_DIM_PX", 80))
        for img in images:
            try:
                w = int(getattr(img, "width", 0) or 0)
                h = int(getattr(img, "height", 0) or 0)
                path = getattr(img, "path", "") or ""
                idx = int(getattr(img, "index", 0) or 0)
            except Exception:
                continue
            if not path or not os.path.isfile(path):
                continue
            if w < min_dim and h < min_dim:
                continue
            try:
                raw = run_paddleocr(path)
            except Exception as exc:
                warnings.warn(
                    f"[PDFParser] page {page_num} img {idx}: regional OCR "
                    f"failed ({type(exc).__name__}: {exc})"
                )
                continue
            text = (raw.get("text") or "").strip()
            if not text:
                continue
            results.append({
                "image_index": idx,
                "image_path":  path,
                "text":        text,
                "confidence":  raw.get("confidence", 0.0),
                "blocks":      raw.get("blocks", []),
                "ocr_engine":  raw.get("ocr_engine", "paddleocr"),
            })
            if verbose:
                print(f"[PDFParser] page {page_num} img {idx}: regional OCR "
                      f"→ {len(text)} chars, conf={raw.get('confidence', 0):.2f}")
        return results
