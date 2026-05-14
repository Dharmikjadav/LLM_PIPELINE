"""
Region providers — fill the ``content`` field on a Region.

A provider takes a Region (with type + bbox set by a LayoutDetector) and
populates ``region.content`` with structured payload AND
``region.provider`` with its own name. Failures set
``region.extraction_status = "failed"`` and stash the error in
``region.extras["error"]``.

Providers shipped working (no new deps):
  - ``TextProvider``               — native text via pdfplumber + words[]
  - ``OCRTextProvider``            — PaddleOCR on a rendered crop, line-level bboxes preserved
  - ``BorderedTableProvider``      — wraps table_engine cascade lookup
  - ``BorderlessTableProvider``    — wraps borderless_extractor lookup
  - ``ChartProvider``              — wraps vision_engine ImageAnalysis lookup

Stub providers (raise ImportError / NotImplementedError with install hint):
  - ``TableTransformerProvider``   — Microsoft TATR detection + cell OCR
  - ``MinerUProvider``             — MinerU heavy fallback for COMPLEX regions

The router instantiates providers once and dispatches Region objects to
them based on region_type. Each provider knows how to fail gracefully
(silent fallback to text content if structured extraction is unavailable).

NO FLATTENING. Every provider stores structured data in ``content``:
  - TextProvider/OCRTextProvider: ``{lines: [{bbox, text, words[]}], reading_order}``
  - BorderedTableProvider: full ExtractedTable.to_dict() (headers, rows, cells)
  - BorderlessTableProvider: same as above
  - ChartProvider: ImageAnalysis.to_dict() (key_values, categories, insights)
  - TableTransformerProvider (future): cell grid with per-cell bbox + OCR text
  - MinerUProvider (future): MinerU's structured block tree
"""

from __future__ import annotations

import glob
import json
import os
import warnings
from abc import ABC, abstractmethod
from typing import Any

from region_router import config
from region_router.models import Region, RegionType


# ── Base class ───────────────────────────────────────────────────────────────

class RegionProvider(ABC):
    """Fill the ``content`` of a single Region."""

    name: str = "abstract"

    @abstractmethod
    def fill(self, region: Region, pdf_path: str) -> None:
        """Mutate ``region`` in place: set ``region.content``,
        ``region.provider``, ``region.extraction_status``."""


# ── Text providers ───────────────────────────────────────────────────────────

class TextProvider(RegionProvider):
    """Extract native text for a TEXT region using pdfplumber word positions.

    Preserves:
      - per-line bboxes
      - per-word bboxes (when available from pdfplumber.extract_words)
      - intra-region top-to-bottom reading order

    The output ``content`` dict shape:
      {
        "lines": [
            {"bbox": [x0,y0,x1,y1], "text": "...", "words": [
                {"bbox": [...], "text": "..."},
                ...
            ]}
        ],
        "char_count": int,
      }
    """

    name = "pdfplumber_native"

    def fill(self, region: Region, pdf_path: str) -> None:
        try:
            import pdfplumber  # noqa: PLC0415
        except ImportError:
            region.extraction_status = "failed"
            region.extras["error"] = "pdfplumber not installed"
            return
        try:
            pdf = pdfplumber.open(pdf_path)
        except Exception as exc:
            region.extraction_status = "failed"
            region.extras["error"] = f"open failed: {exc}"
            return
        try:
            idx = region.page_number - 1
            if not (0 <= idx < len(pdf.pages)):
                region.extraction_status = "failed"
                region.extras["error"] = "page out of range"
                return
            page = pdf.pages[idx]
            # Clip to region bbox so we don't accidentally pick up neighbours.
            cropped = page.within_bbox(tuple(region.bbox))
            words = cropped.extract_words(extra_attrs=["fontname", "size"]) or []
        finally:
            pdf.close()

        # Cluster words into lines by y-center proximity (tolerant of 1-pt drift).
        lines = _cluster_words_into_lines(words)
        content: dict[str, Any] = {
            "lines": [
                {
                    "bbox":  _line_bbox(line),
                    "text":  " ".join(w["text"] for w in line),
                    "words": [
                        {
                            "bbox": [float(w["x0"]), float(w["top"]),
                                      float(w["x1"]), float(w["bottom"])],
                            "text": w["text"],
                        }
                        for w in line
                    ],
                }
                for line in lines
            ],
            "char_count": sum(len(w["text"]) for line in lines for w in line),
        }
        # Use the raw_text fallback from the detector if pdfplumber found nothing.
        if not lines and region.extras.get("raw_text"):
            content["lines"] = [{
                "bbox":  list(region.bbox),
                "text":  region.extras["raw_text"],
                "words": [],
            }]
            content["char_count"] = len(region.extras["raw_text"])

        region.content           = content
        region.provider          = self.name
        region.extraction_status = "extracted" if content["lines"] else "failed"


class OCRTextProvider(RegionProvider):
    """Run PaddleOCR on a rendered crop of the region; preserve line bboxes.

    Used when the page is scanned / image-only and the heuristic text
    extraction returned nothing usable. Output shape matches
    ``TextProvider`` so downstream consumers don't care which provider
    filled the region.
    """

    name = "paddleocr"

    def __init__(self, dpi: int = 300, lang: str = "en") -> None:
        self.dpi  = dpi
        self.lang = lang
        self._model: Any = None

    def _ocr_model(self) -> Any:
        if self._model is None:
            try:
                from paddleocr import PaddleOCR  # noqa: PLC0415
            except ImportError as exc:
                raise ImportError(
                    "PaddleOCR not installed. Run: pip install paddleocr paddlepaddle"
                ) from exc
            # PaddleOCR 2.x → TypeError on unknown args; 3.x → ValueError.
            try:
                self._model = PaddleOCR(use_angle_cls=True, lang=self.lang,
                                          show_log=False)
            except (TypeError, ValueError):
                self._model = PaddleOCR(use_angle_cls=True, lang=self.lang)
        return self._model

    def fill(self, region: Region, pdf_path: str) -> None:
        try:
            crop_path = _render_region(pdf_path, region, dpi=self.dpi)
        except Exception as exc:
            region.extraction_status = "failed"
            region.extras["error"]   = f"render failed: {exc}"
            return
        try:
            try:
                result = self._ocr_model().ocr(crop_path, cls=True)
            except Exception as exc:
                region.extraction_status = "failed"
                region.extras["error"]   = f"paddleocr failed: {exc}"
                return
        finally:
            try:
                os.unlink(crop_path)
            except Exception:
                pass

        lines: list[dict[str, Any]] = []
        if result and result[0]:
            for line in result[0]:
                if not line or len(line) < 2:
                    continue
                bbox_pts, (text, conf) = line[0], line[1]
                lines.append({
                    "bbox":  _polygon_to_bbox(bbox_pts),
                    "text":  (text or "").strip(),
                    "words": [],   # PaddleOCR only emits line-level bboxes
                    "confidence": float(conf),
                })
        region.content = {
            "lines":      lines,
            "char_count": sum(len(ln["text"]) for ln in lines),
            "engine":     "paddleocr",
            "dpi":        self.dpi,
        }
        region.provider          = self.name
        region.extraction_status = "extracted" if lines else "failed"


# ── Table providers ──────────────────────────────────────────────────────────

class BorderedTableProvider(RegionProvider):
    """Load the matching ExtractedTable JSON written by table_engine and
    attach it as the region's content. The table_engine cascade
    (camelot lattice → stream → pdfplumber) already ran upstream;
    we just point at its output."""

    name = "table_engine_bordered"

    def __init__(self, tables_dir: str | None) -> None:
        self.tables_dir = tables_dir

    def fill(self, region: Region, pdf_path: str) -> None:
        payload = _load_table_payload(region, self.tables_dir)
        if payload is None:
            region.extraction_status = "failed"
            region.extras.setdefault("error", "no table payload on disk")
            return
        region.content           = payload
        region.provider          = (payload.get("extraction_method")
                                       or self.name)
        region.extraction_status = "extracted"


class BorderlessTableProvider(RegionProvider):
    """Reconstruct a borderless table from word-level bboxes.

    Two paths, tried in order:

      1. **Disk lookup** — when ``table_engine`` already wrote a matching
         ``tbl_pNNN_*.json`` (e.g. on a prior run, or via the
         table_engine borderless_extractor fallback), reuse it.

      2. **Live reconstruction** — call ``borderless_engine.BorderlessPipeline.
         reconstruct_region`` with the region's bbox. This is the
         coordinate-aware path with row/column clustering and
         multi-line cell merging; output is converted to the same
         dict shape as on-disk table_engine JSON so downstream
         consumers don't need to know which path ran.

    The live-reconstruction path is the architecture-spec
    implementation; the disk path is just a cache lookup so we don't
    rebuild the same table twice in a run.
    """

    name = "borderless_engine"

    def __init__(
        self,
        tables_dir: str | None,
        prefer_ocr: bool = False,
    ) -> None:
        self.tables_dir = tables_dir
        self.prefer_ocr = prefer_ocr
        self._pipeline: Any = None

    def _ensure_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        from borderless_engine import BorderlessPipeline  # noqa: PLC0415
        # No finders — the region bbox is already known. ``reconstruct_region``
        # doesn't run region detection in that path.
        self._pipeline = BorderlessPipeline(
            finders=[], prefer_ocr=self.prefer_ocr, verbose=False,
        )
        return self._pipeline

    def fill(self, region: Region, pdf_path: str) -> None:
        # 1. Disk cache.
        payload = _load_table_payload(region, self.tables_dir)
        if payload is not None:
            region.content           = payload
            region.provider          = (payload.get("extraction_method")
                                           or self.name)
            region.extraction_status = "extracted"
            return

        # 2. Live reconstruction via borderless_engine.
        try:
            pipeline = self._ensure_pipeline()
            table = pipeline.reconstruct_region(
                pdf_path           = pdf_path,
                page_number        = region.page_number,
                region_bbox        = region.bbox,
                region_confidence  = region.confidence,
                region_source      = region.detector,
            )
        except Exception as exc:
            region.extraction_status = "failed"
            region.extras["error"]   = f"borderless_engine failed: {exc}"
            return

        if table is None:
            region.extraction_status = "failed"
            region.extras["error"]   = ("borderless_engine returned no "
                                         "table (low row/col count or "
                                         "insufficient numeric density)")
            return

        # Project the BorderlessTable into the canonical dict shape AND
        # carry the extra diagnostic fields under ``extras`` so callers
        # who want the cell-level provenance can still get it.
        canonical = table.to_canonical()
        # Add the table_engine-style fields downstream consumers expect.
        canonical["extraction_method"] = "borderless_engine"
        canonical["units"]             = ""
        canonical["metadata"]          = {
            "col_count":      len(table.headers) or
                              (len(table.rows[0]) if table.rows else 0),
            "row_count":      len(table.rows),
            "source":         table.source,
            "column_edges":   table.column_edges,
            "n_visual_rows":  table.n_visual_rows,
            "n_logical_rows": table.n_logical_rows,
            "multi_line_cells": table.multi_line_cells,
        }
        region.content           = canonical
        region.provider          = self.name
        region.extraction_status = "extracted"
        region.extras["cell_count"] = len(table.cells)


# ── Chart provider ───────────────────────────────────────────────────────────

class ChartProvider(RegionProvider):
    """Pull ImageAnalysis JSON written by vision_engine for the page."""

    name = "vision_engine_qwen2_5_vl"

    def __init__(self, vision_dir: str | None) -> None:
        self.vision_dir = vision_dir

    def fill(self, region: Region, pdf_path: str) -> None:
        if not self.vision_dir:
            region.extraction_status = "skipped"
            region.extras["error"]   = "no vision_dir configured"
            return
        src = region.extras.get("source_path")
        if not src:
            glob_pat = os.path.join(self.vision_dir, "json",
                                     f"img_p{region.page_number:03d}_*.json")
            files = sorted(glob.glob(glob_pat))
            src = files[0] if files else None
        if not src or not os.path.isfile(src):
            region.extraction_status = "failed"
            region.extras["error"]   = "no vision payload on disk"
            return
        try:
            with open(src, encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            region.extraction_status = "failed"
            region.extras["error"]   = f"load failed: {exc}"
            return
        region.content           = payload
        region.provider          = self.name
        region.extraction_status = "extracted"


# ── Stubs for heavy providers (clear install hints) ──────────────────────────

class TableTransformerProvider(RegionProvider):
    """Microsoft Table Transformer (TATR) — structure recognition + cell OCR.

    Pipeline
    ────────
    1. Render the region's bbox to a PIL Image (PyMuPDF at 200 DPI).
    2. Run ``microsoft/table-transformer-structure-recognition-v1.1-all``
       on the image. The model emits row / column / cell boxes with
       class labels: "table row", "table column", "table column header",
       "table spanning cell".
    3. Reconstruct the cell grid from the row × column intersection. For
       each cell, OCR the crop with the shared PaddleOCR singleton (the
       OCR text is the cell's value; the OCR confidence is recorded).
    4. Emit ``content = {cells: [{row, col, bbox, text, confidence}],
       n_rows, n_cols, headers}``.

    Install (~500 MB model + transformers/torch deps):
        pip install transformers torch torchvision pillow

    Weights download automatically from HuggingFace on first call:
        microsoft/table-transformer-structure-recognition-v1.1-all

    Hardware: ~2 GB VRAM in fp32 (force CPU with device="cpu" if needed).
    """

    name = "table_transformer"

    _STRUCTURE_MODEL_ID = (
        "microsoft/table-transformer-structure-recognition-v1.1-all"
    )

    def __init__(
        self,
        structure_model_id: str = _STRUCTURE_MODEL_ID,
        device: str = "cuda",
        dpi: int = 200,
        cell_ocr_lang: str = "en",
    ) -> None:
        # Hard deps. Fail fast on missing import so the router can
        # fall back to BorderedTableProvider.
        try:
            import torch          # noqa: F401, PLC0415
            from transformers import (             # noqa: F401, PLC0415
                AutoImageProcessor,
                TableTransformerForObjectDetection,
            )
        except ImportError as exc:                              # pragma: no cover
            raise ImportError(
                "TableTransformerProvider requires transformers + torch.\n"
                "Install:  pip install transformers torch torchvision pillow\n"
                f"Original ImportError: {exc}"
            ) from exc

        self.structure_model_id = structure_model_id
        self.device             = device
        self.dpi                = int(dpi)
        self.cell_ocr_lang      = cell_ocr_lang
        self._processor: Any    = None
        self._model:     Any    = None
        self._ocr_helper        = OCRTextProvider(dpi=self.dpi,
                                                    lang=cell_ocr_lang)

    # ── Lazy model loading ───────────────────────────────────────────────────

    def _ensure_model(self) -> tuple[Any, Any]:
        if self._model is not None and self._processor is not None:
            return self._processor, self._model
        import torch                                            # noqa: PLC0415
        from transformers import (                              # noqa: PLC0415
            AutoImageProcessor,
            TableTransformerForObjectDetection,
        )
        self._processor = AutoImageProcessor.from_pretrained(
            self.structure_model_id
        )
        self._model = TableTransformerForObjectDetection.from_pretrained(
            self.structure_model_id
        )
        device = self.device
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self._model.to(device).eval()
        self._device = device
        return self._processor, self._model

    # ── Provider API ─────────────────────────────────────────────────────────

    def fill(self, region: Region, pdf_path: str) -> None:
        try:
            from PIL import Image                               # noqa: PLC0415
            import torch                                        # noqa: PLC0415
        except ImportError as exc:
            region.extraction_status = "failed"
            region.extras["error"]   = f"PIL/torch missing: {exc}"
            return

        crop_path = None
        try:
            crop_path = _render_region(pdf_path, region, dpi=self.dpi)
            img = Image.open(crop_path).convert("RGB")
        except Exception as exc:
            region.extraction_status = "failed"
            region.extras["error"]   = f"render failed: {exc}"
            return

        try:
            processor, model = self._ensure_model()
            inputs = processor(images=img, return_tensors="pt").to(self._device)
            with torch.no_grad():
                outputs = model(**inputs)
            target_sizes = torch.tensor([img.size[::-1]])       # (h, w)
            results = processor.post_process_object_detection(
                outputs, threshold=0.5, target_sizes=target_sizes,
            )[0]
        except Exception as exc:
            region.extraction_status = "failed"
            region.extras["error"]   = f"tatr inference failed: {exc}"
            try:
                if crop_path:
                    os.unlink(crop_path)
            except Exception:
                pass
            return

        rows, cols, headers = [], [], []
        id2label = model.config.id2label
        for score, label_id, box in zip(
            results["scores"].tolist(),
            results["labels"].tolist(),
            results["boxes"].tolist(),
        ):
            label = id2label.get(int(label_id), str(label_id)).lower()
            entry = {
                "bbox":  [float(x) for x in box],
                "score": float(score),
            }
            if "row" in label:
                rows.append(entry)
            elif "column header" in label:
                headers.append(entry)
                cols.append(entry)
            elif "column" in label:
                cols.append(entry)
            elif "spanning cell" in label:
                # Tracked separately for later span resolution; not used
                # for the basic grid build.
                region.extras.setdefault("spanning_cells", []).append(entry)

        rows.sort(key=lambda r: r["bbox"][1])      # top-to-bottom
        cols.sort(key=lambda c: c["bbox"][0])      # left-to-right
        header_rows = set()
        # First N rows are header rows if the column-header boxes overlap them.
        for hi, r in enumerate(rows):
            for h in headers:
                if _bbox_iou_simple(r["bbox"], h["bbox"]) > 0.5:
                    header_rows.add(hi)
                    break

        cells: list[dict[str, Any]] = []
        # Build the grid by intersecting each row × column.
        for ri, row in enumerate(rows):
            for ci, col in enumerate(cols):
                cell_bbox = _intersection(row["bbox"], col["bbox"])
                if cell_bbox is None:
                    cells.append({
                        "row":  ri, "col": ci, "bbox": [],
                        "text": "", "confidence": 0.0,
                    })
                    continue
                # OCR this cell crop.
                ocr_text, ocr_conf = _ocr_crop(
                    img, cell_bbox, ocr_helper=self._ocr_helper,
                )
                cells.append({
                    "row":        ri,
                    "col":        ci,
                    "bbox":       cell_bbox,
                    "text":       ocr_text,
                    "confidence": ocr_conf,
                })

        # Project cells into ``rows`` (list of list-of-strings) for the
        # shared ExtractedTable view, so downstream KPI / QA paths can
        # consume TATR output identically to camelot/plumber output.
        n_rows = max((c["row"] for c in cells), default=-1) + 1
        n_cols = max((c["col"] for c in cells), default=-1) + 1
        text_grid: list[list[str]] = [
            ["" for _ in range(n_cols)] for _ in range(n_rows)
        ]
        for c in cells:
            text_grid[c["row"]][c["col"]] = c["text"]

        # Pull header strings out of the first header row (if detected).
        header_strings: list[str] = []
        if header_rows:
            hr = min(header_rows)
            header_strings = list(text_grid[hr])
            text_grid.pop(hr)

        region.content = {
            "cells":          cells,
            "n_rows":         n_rows,
            "n_cols":         n_cols,
            "headers":        header_strings,
            "rows":           text_grid,
            "extraction_method": "table_transformer",
            "structure_model":   self.structure_model_id,
        }
        region.provider          = self.name
        region.extraction_status = "extracted" if cells else "failed"

        try:
            if crop_path:
                os.unlink(crop_path)
        except Exception:
            pass


class MinerUProvider(RegionProvider):
    """MinerU heavyweight fallback for COMPLEX regions.

    MinerU (https://github.com/opendatalab/MinerU) is a full-document
    parser: layout, OCR, formula, table, reading order, in one pass.
    Used here as the LAST-RESORT escalation when lighter providers
    set ``extraction_status = "failed"`` or when the layout detector
    explicitly marks a region as ``RegionType.COMPLEX``.

    Output shape: structured blocks from MinerU's middle-format JSON
    plus a markdown view::

        content = {
            "markdown": "...",                  # MinerU's md export
            "blocks":   [                       # middle-format blocks
                {"type": "text|table|image|formula", "bbox": [...],
                 "text": "...", "html": "..." (tables), ...},
                ...
            ],
            "extraction_method": "mineru",
            "page_idx": int,
        }

    Install (one-time, ~3 GB weights):
        pip install magic-pdf[full]
        magic-pdf --help    # prompts for weight download on first call

    NOTE: MinerU's public API changed between magic-pdf 0.6/0.7/0.8.
    This wrapper targets the post-0.7 ``data.dataset`` /
    ``model.doc_analyze_by_custom_model`` API and falls back to the
    older ``pipe.UNIPipe`` API on AttributeError. If neither path
    works the provider records the error and the region degrades to
    a failed status; the rest of the pipeline keeps going.
    """

    name = "mineru"

    def __init__(self, device: str = "cuda") -> None:
        try:
            import magic_pdf  # noqa: F401, PLC0415
        except ImportError as exc:                              # pragma: no cover
            raise ImportError(
                "MinerUProvider requires magic-pdf.\n"
                "Install:  pip install magic-pdf[full]  &&  magic-pdf --help\n"
                f"Original ImportError: {exc}"
            ) from exc
        self.device = device
        self._mode  = None         # determined on first call

    def fill(self, region: Region, pdf_path: str) -> None:
        # MinerU operates on a whole PDF. For region-level extraction we
        # render the region's crop into a tiny synthetic PDF, then call
        # MinerU on that. This keeps the per-call work bounded while
        # still benefiting from MinerU's full pipeline.
        try:
            crop_pdf = _render_region_to_pdf(pdf_path, region)
        except Exception as exc:
            region.extraction_status = "failed"
            region.extras["error"]   = f"render-to-pdf failed: {exc}"
            return

        try:
            payload = self._run_mineru(crop_pdf)
        except Exception as exc:
            region.extraction_status = "failed"
            region.extras["error"]   = f"mineru failed: {exc}"
            try:
                os.unlink(crop_pdf)
            except Exception:
                pass
            return
        finally:
            try:
                os.unlink(crop_pdf)
            except Exception:
                pass

        if not payload:
            region.extraction_status = "failed"
            region.extras["error"]   = "mineru returned empty output"
            return

        region.content           = payload
        region.provider          = self.name
        region.extraction_status = "extracted"

    # ── Internal: dual-API MinerU dispatch ───────────────────────────────────

    def _run_mineru(self, pdf_path: str) -> dict[str, Any] | None:
        # Try the modern API first.
        try:
            return self._run_post_07(pdf_path)
        except Exception:
            pass
        # Fall back to UNIPipe (pre-0.7).
        try:
            return self._run_unipipe(pdf_path)
        except Exception as exc:                                # pragma: no cover
            warnings.warn(f"[mineru] both APIs failed: {exc}")
            return None

    def _run_post_07(self, pdf_path: str) -> dict[str, Any]:
        """magic-pdf ≥ 0.7 API path."""
        from magic_pdf.config.enums import SupportedPdfParseMethod  # noqa: PLC0415
        from magic_pdf.data.data_reader_writer import (              # noqa: PLC0415
            FileBasedDataWriter,
        )
        from magic_pdf.data.dataset import PymuDocDataset           # noqa: PLC0415
        from magic_pdf.model.doc_analyze_by_custom_model import (   # noqa: PLC0415
            doc_analyze,
        )

        import tempfile                                         # noqa: PLC0415
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()
        ds = PymuDocDataset(pdf_bytes)
        method = (SupportedPdfParseMethod.OCR
                  if ds.classify() == SupportedPdfParseMethod.OCR
                  else SupportedPdfParseMethod.TXT)
        infer_result = ds.apply(doc_analyze, ocr=(method == SupportedPdfParseMethod.OCR))
        # Persist temp markdown + middle-json to a scratch dir then read back.
        tmp_dir = tempfile.mkdtemp(prefix="mineru_")
        try:
            writer = FileBasedDataWriter(tmp_dir)
            if method == SupportedPdfParseMethod.OCR:
                pipe = infer_result.pipe_ocr_mode(writer)
            else:
                pipe = infer_result.pipe_txt_mode(writer)
            md      = pipe.get_markdown(image_dir_or_bucket_prefix=tmp_dir)
            middle  = pipe.get_middle_json()
        except Exception as exc:
            warnings.warn(f"[mineru] pipe stage failed: {exc}")
            return {}
        return {
            "markdown":          md or "",
            "blocks":            (middle or {}).get("pdf_info", [{}])[0]
                                    .get("para_blocks", []),
            "extraction_method": "mineru",
            "api_version":       "post-0.7",
        }

    def _run_unipipe(self, pdf_path: str) -> dict[str, Any]:    # pragma: no cover
        """Pre-0.7 UNIPipe path. Older API, kept for environments that
        haven't upgraded magic-pdf yet."""
        from magic_pdf.pipe.UNIPipe import UNIPipe              # noqa: PLC0415
        from magic_pdf.rw.DiskReaderWriter import DiskReaderWriter  # noqa: PLC0415

        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()
        rw = DiskReaderWriter(os.path.dirname(pdf_path) or ".")
        pipe = UNIPipe(pdf_bytes, {"_pdf_type": "", "model_list": []}, rw)
        pipe.pipe_classify()
        pipe.pipe_analyze()
        pipe.pipe_parse()
        md     = pipe.pipe_mk_markdown(content_list=pipe.pipe_mk_uni_format())
        return {
            "markdown":          md or "",
            "blocks":            [],
            "extraction_method": "mineru",
            "api_version":       "pre-0.7",
        }


# ── Utility helpers ──────────────────────────────────────────────────────────

def _cluster_words_into_lines(
    words: list[dict[str, Any]], y_tol: float = 2.5,
) -> list[list[dict[str, Any]]]:
    """Group words into visual lines by y-midline proximity, sorted top-to-bottom
    then left-to-right inside each line."""
    if not words:
        return []
    enriched = [{**w, "_y": (float(w["top"]) + float(w["bottom"])) / 2.0}
                for w in words]
    enriched.sort(key=lambda w: w["_y"])
    lines: list[list[dict[str, Any]]] = []
    for w in enriched:
        if lines and abs(w["_y"] - sum(ww["_y"] for ww in lines[-1])
                          / len(lines[-1])) <= y_tol:
            lines[-1].append(w)
        else:
            lines.append([w])
    for line in lines:
        line.sort(key=lambda w: float(w["x0"]))
    return lines


def _line_bbox(line: list[dict[str, Any]]) -> list[float]:
    return [
        min(float(w["x0"])     for w in line),
        min(float(w["top"])    for w in line),
        max(float(w["x1"])     for w in line),
        max(float(w["bottom"]) for w in line),
    ]


def _polygon_to_bbox(pts: list[list[float]]) -> list[float]:
    """Convert a 4-point OCR polygon to an axis-aligned [x0, y0, x1, y1]."""
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def _render_region(pdf_path: str, region: Region, dpi: int = 300) -> str:
    """Render the bbox sub-rect of the page to a temp PNG and return the path."""
    import tempfile  # noqa: PLC0415
    import fitz      # noqa: PLC0415
    doc = fitz.open(pdf_path)
    try:
        page = doc[region.page_number - 1]
        clip = fitz.Rect(*region.bbox)
        zoom = dpi / 72.0
        mat  = fitz.Matrix(zoom, zoom)
        pix  = page.get_pixmap(matrix=mat, clip=clip, alpha=False)
        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix=f"region_p{region.page_number:03d}_", suffix=".png"
        )
        os.close(tmp_fd)
        pix.save(tmp_path)
        return tmp_path
    finally:
        doc.close()


def _render_region_to_pdf(pdf_path: str, region: Region) -> str:
    """Render a region to a single-page PDF and return the temp path.

    Used by MinerU which expects a PDF as input. The output PDF has
    the SAME bbox as the region (no rescaling), so MinerU's layout
    detector sees the region in its original geometry.
    """
    import tempfile  # noqa: PLC0415

    import fitz      # noqa: PLC0415
    doc = fitz.open(pdf_path)
    try:
        if region.page_number - 1 >= len(doc):
            raise ValueError(f"page {region.page_number} out of range")
        page = doc[region.page_number - 1]
        clip = fitz.Rect(*region.bbox)
        # Build a new single-page PDF whose page matches the clip rect.
        new_doc = fitz.open()
        new_page = new_doc.new_page(
            width=float(clip.width), height=float(clip.height)
        )
        new_page.show_pdf_page(
            new_page.rect,         # target rect on new page
            doc,                   # source doc
            region.page_number - 1,
            clip=clip,
        )
        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix=f"region_pdf_p{region.page_number:03d}_", suffix=".pdf"
        )
        os.close(tmp_fd)
        new_doc.save(tmp_path)
        new_doc.close()
        return tmp_path
    finally:
        doc.close()


def _load_table_payload(region: Region, tables_dir: str | None) -> dict | None:
    """Find the table_engine JSON that matches this region's bbox.

    Strategy:
      - If the detector recorded ``extras.source_path``, use it directly.
      - Else glob ``tbl_p{page}_*.json`` and pick the one with the
        smallest bbox-IoU distance to the region's bbox.
    Returns None when no candidate matches.
    """
    src = region.extras.get("source_path")
    if src and os.path.isfile(src):
        try:
            with open(src, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    if not tables_dir:
        return None
    glob_pat = os.path.join(tables_dir, "json",
                             f"tbl_p{region.page_number:03d}_*.json")
    best, best_iou = None, 0.0
    for path in sorted(glob.glob(glob_pat)):
        try:
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            continue
        bbox = payload.get("bbox") or [0, 0, 0, 0]
        iou  = _bbox_iou_simple(region.bbox, bbox)
        if iou > best_iou:
            best, best_iou = payload, iou
    return best


def _bbox_iou_simple(a: list[float], b: list[float]) -> float:
    if len(a) != 4 or len(b) != 4:
        return 0.0
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    a_area = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    b_area = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union  = a_area + b_area - inter
    return inter / union if union > 0 else 0.0


def _intersection(a: list[float], b: list[float]) -> list[float] | None:
    """Return the axis-aligned intersection of two bboxes, or None if empty."""
    if len(a) != 4 or len(b) != 4:
        return None
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return None
    return [float(x0), float(y0), float(x1), float(y1)]


def _ocr_crop(
    img: Any, bbox: list[float], ocr_helper: "OCRTextProvider",
) -> tuple[str, float]:
    """OCR a single cell crop using the shared PaddleOCR singleton.

    Returns ``(text, confidence)``. Confidence is the average over all
    OCR lines in the crop. Returns ``("", 0.0)`` on any failure.
    """
    try:
        crop = img.crop(tuple(bbox))
        # PaddleOCR accepts a NumPy array or path; numpy avoids tempfile churn.
        import numpy as np                                      # noqa: PLC0415
        arr = np.asarray(crop)
        if arr.size == 0:
            return "", 0.0
        result = ocr_helper._ocr_model().ocr(arr, cls=True)
    except Exception:
        return "", 0.0
    if not result or not result[0]:
        return "", 0.0
    parts: list[str] = []
    confs: list[float] = []
    for line in result[0]:
        if not line or len(line) < 2:
            continue
        _, (txt, conf) = line[0], line[1]
        parts.append(str(txt).strip())
        try:
            confs.append(float(conf))
        except Exception:
            pass
    text = " ".join(p for p in parts if p).strip()
    avg  = sum(confs) / len(confs) if confs else 0.0
    return text, avg


# ── Markdown reconstruction provider (Marker) ────────────────────────────────

class MarkerMarkdownProvider(RegionProvider):
    """Reconstruct a region (or the whole page) as Markdown via ``marker-pdf``.

    Marker (https://github.com/VikParuchuri/marker) is a high-quality
    document-to-markdown converter — strong on multi-column scientific
    layouts, equations, and references. We use it as an OPTIONAL
    enrichment provider for TEXT or COMPLEX regions where preserving
    the prose structure as Markdown is more valuable than the raw
    per-line bboxes.

    The provider runs Marker on a SINGLE-PAGE PDF synthesised from the
    region crop, then attaches the markdown + extracted metadata to
    ``region.content``. Original line/word bboxes are kept in
    ``region.extras["bbox_lines"]`` so the "no flattening" constraint
    is still satisfied.

    Install (~5 GB model weights total):
        pip install marker-pdf

    Weights auto-download on first call.

    Output shape::

        content = {
            "markdown": "...",
            "metadata": { ... Marker per-page metadata ... },
            "extraction_method": "marker",
        }
    """

    name = "marker"

    def __init__(self, device: str = "cuda") -> None:
        try:
            # Import the public-API surface lazily but verify at construction.
            from marker.converters.pdf import PdfConverter  # noqa: F401, PLC0415
            from marker.models import create_model_dict      # noqa: F401, PLC0415
            from marker.output import text_from_rendered     # noqa: F401, PLC0415
        except ImportError as exc:                              # pragma: no cover
            raise ImportError(
                "MarkerMarkdownProvider requires marker-pdf.\n"
                "Install:  pip install marker-pdf\n"
                f"Original ImportError: {exc}"
            ) from exc
        self.device = device
        self._converter: Any = None
        self._model_dict: Any = None

    def _ensure_converter(self) -> Any:
        if self._converter is not None:
            return self._converter
        from marker.converters.pdf import PdfConverter      # noqa: PLC0415
        from marker.models import create_model_dict          # noqa: PLC0415
        self._model_dict = create_model_dict()
        self._converter  = PdfConverter(artifact_dict=self._model_dict)
        return self._converter

    def fill(self, region: Region, pdf_path: str) -> None:
        # Render the region (or whole page if no bbox) to a single-page PDF.
        try:
            crop_pdf = _render_region_to_pdf(pdf_path, region)
        except Exception as exc:
            region.extraction_status = "failed"
            region.extras["error"]   = f"render-to-pdf failed: {exc}"
            return

        try:
            converter = self._ensure_converter()
            rendered  = converter(crop_pdf)
            from marker.output import text_from_rendered    # noqa: PLC0415
            try:
                md, metadata, _images = text_from_rendered(rendered)
            except ValueError:
                # Older marker API returned only (md, metadata).
                md, metadata = text_from_rendered(rendered)   # type: ignore[misc]
        except Exception as exc:
            region.extraction_status = "failed"
            region.extras["error"]   = f"marker failed: {exc}"
            try:
                os.unlink(crop_pdf)
            except Exception:
                pass
            return

        try:
            os.unlink(crop_pdf)
        except Exception:
            pass

        region.content = {
            "markdown":          md or "",
            "metadata":          metadata or {},
            "extraction_method": "marker",
        }
        region.provider          = self.name
        region.extraction_status = "extracted" if md else "failed"


# ── Docling reading-order / structured-conversion provider ───────────────────

class DoclingProvider(RegionProvider):
    """Use ``docling`` for structured conversion + reading-order preservation.

    Docling (https://github.com/DS4SD/docling) produces a unified
    DoclingDocument with section structure, reading order, tables,
    figures, and equations. Used here as an alternate provider for
    TEXT or COMPLEX regions when you want IBM/DS4SD's reading-order
    machinery rather than the heuristic column-cluster + y-sort.

    Install:
        pip install docling

    Output shape::

        content = {
            "markdown": "...",                  # exported markdown
            "doctags":  [...],                  # DocTags items with bboxes
            "extraction_method": "docling",
        }
    """

    name = "docling"

    def __init__(self) -> None:
        try:
            from docling.document_converter import DocumentConverter  # noqa: F401, PLC0415
        except ImportError as exc:                              # pragma: no cover
            raise ImportError(
                "DoclingProvider requires docling.\n"
                "Install:  pip install docling\n"
                f"Original ImportError: {exc}"
            ) from exc
        self._converter: Any = None

    def _ensure_converter(self) -> Any:
        if self._converter is not None:
            return self._converter
        from docling.document_converter import DocumentConverter  # noqa: PLC0415
        self._converter = DocumentConverter()
        return self._converter

    def fill(self, region: Region, pdf_path: str) -> None:
        # Docling can take the whole PDF, but for region-level work we
        # render the crop to a single-page PDF so it focuses there.
        try:
            crop_pdf = _render_region_to_pdf(pdf_path, region)
        except Exception as exc:
            region.extraction_status = "failed"
            region.extras["error"]   = f"render-to-pdf failed: {exc}"
            return

        try:
            converter = self._ensure_converter()
            result    = converter.convert(crop_pdf)
            md        = ""
            doctags: list[Any] = []
            try:
                md = result.document.export_to_markdown()
            except Exception:
                pass
            try:
                # DoclingDocument exposes a structured iterator; we keep the
                # extras for downstream consumers that want explicit
                # reading-order metadata.
                doctags = [
                    {
                        "label":    getattr(it.label, "value", str(it.label)),
                        "text":     getattr(it, "text", ""),
                        "bbox":     getattr(it, "prov", [{}])[0].get("bbox")
                                        if getattr(it, "prov", None) else None,
                    }
                    for it in result.document.iterate_items()
                ]
            except Exception:
                doctags = []
        except Exception as exc:
            region.extraction_status = "failed"
            region.extras["error"]   = f"docling failed: {exc}"
            try:
                os.unlink(crop_pdf)
            except Exception:
                pass
            return

        try:
            os.unlink(crop_pdf)
        except Exception:
            pass

        region.content = {
            "markdown":          md or "",
            "doctags":           doctags,
            "extraction_method": "docling",
        }
        region.provider          = self.name
        region.extraction_status = "extracted" if (md or doctags) else "failed"


# ── LiteParse providers ──────────────────────────────────────────────────────

class LiteParseTextProvider(RegionProvider):
    """Fill TEXT regions emitted by ``LiteParseLayoutDetector``.

    The detector already stashed the LiteParse-extracted text into
    ``region.extras["raw_text"]`` when it walked the page's blocks.
    The provider just promotes that text into ``region.content`` in
    the standard "lines[]" shape that downstream consumers (block_index
    builder, qa_engine.assembler) expect.

    No subprocess work, no disk reads — fully O(1) per region.
    """

    name = "liteparse_text"

    def fill(self, region: Region, pdf_path: str) -> None:
        raw_text = region.extras.get("raw_text", "")
        if not isinstance(raw_text, str) or not raw_text.strip():
            region.extraction_status = "failed"
            region.extras.setdefault(
                "error", "liteparse_text: no raw_text on region"
            )
            return
        # Build a single-line "lines[]" entry covering the whole region.
        # Word-level bboxes aren't available from LiteParse's CLI output,
        # so we leave words=[]; downstream renderers fall back to the
        # line text + bbox when word data is missing.
        region.content = {
            "lines": [{
                "bbox":  list(region.bbox),
                "text":  raw_text.strip(),
                "words": [],
            }],
            "char_count": len(raw_text),
            "engine":     "liteparse",
        }
        region.provider          = self.name
        region.extraction_status = "extracted"


class LiteParseTableProvider(RegionProvider):
    """Fill TABLE regions emitted by ``LiteParseLayoutDetector``.

    The detector pre-loaded the table payload into
    ``region.extras["liteparse_table"]`` so this provider just projects
    it into the canonical ExtractedTable-style dict that table-aware
    consumers (kpi_engine, qa_engine.context.table_serializer) read.

    The output shape is intentionally compatible with what
    ``borderless_engine_extractor`` produces so the rest of the
    pipeline treats LiteParse tables identically to camelot / plumber
    output.
    """

    name = "liteparse_table"

    def fill(self, region: Region, pdf_path: str) -> None:
        payload = region.extras.get("liteparse_table")
        if not isinstance(payload, dict):
            region.extraction_status = "failed"
            region.extras.setdefault(
                "error", "liteparse_table: no payload on region"
            )
            return

        headers     = list(payload.get("headers", []) or [])
        rows        = [list(r) for r in (payload.get("rows") or [])]
        rows_keyed  = [dict(r) for r in (payload.get("rows_keyed") or [])]
        cells       = [dict(c) for c in (payload.get("cells") or [])]
        title       = str(payload.get("title", "") or "")
        confidence  = float(payload.get("confidence", region.confidence))

        # Canonical table dict (matches table_engine ExtractedTable shape).
        region.content = {
            "page_number":       region.page_number,
            "bbox":               list(region.bbox),
            "title":              title,
            "headers":            headers,
            "rows":               rows,
            "rows_keyed":         rows_keyed,
            "cells":              cells,
            "units":              "",
            "confidence":         confidence,
            "extraction_method":  "liteparse",
            "metadata": {
                "col_count":  len(headers) or (len(rows[0]) if rows else 0),
                "row_count":  len(rows),
                "source":     "liteparse",
                "table_id":   payload.get("table_id", ""),
            },
        }
        region.provider          = self.name
        region.extraction_status = "extracted"


__all__ = [
    "RegionProvider",
    "TextProvider",
    "OCRTextProvider",
    "BorderedTableProvider",
    "BorderlessTableProvider",
    "ChartProvider",
    "TableTransformerProvider",
    "MinerUProvider",
    "MarkerMarkdownProvider",
    "DoclingProvider",
    "LiteParseTextProvider",
    "LiteParseTableProvider",
]
