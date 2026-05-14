"""
Layout detection — produce ``Region`` bounding boxes for a single page.

Three detectors are provided:

1. ``HeuristicLayoutDetector`` — works today with no new dependencies.
   Synthesises regions from already-on-disk outputs (pdf_parser layout,
   table_engine JSONs, vision_engine JSONs) plus a direct PyMuPDF scan
   for image rects and text blocks not yet covered. This is the default
   detector — it has the lowest risk and lets the router do real work
   immediately.

2. ``PPStructureLayoutDetector`` — wraps PaddleOCR's PP-Structure. Loads
   lazily; raises ``ImportError`` with an install hint when the
   ``paddleocr`` extras are missing.

3. ``DocLayoutYOLODetector`` — wraps the DocLayout-YOLO model from
   HuggingFace. Stub: raises ``NotImplementedError`` until the user
   installs the model weights and confirms a working ``ultralytics``
   inference. The stub keeps the integration shape stable.

Every detector returns ``list[Region]`` with bbox + region_type +
confidence set. Reading order and content are filled later by the
router and the providers.
"""

from __future__ import annotations

import glob
import json
import os
import warnings
from abc import ABC, abstractmethod
from typing import Any

from region_router import config
from region_router.models import (
    PAGE_TYPE_TO_REGION,
    Region,
    RegionType,
)


# Region priority for overlap resolution (highest first). When two regions
# overlap by more than config.OVERLAP_IOU_THRESHOLD, the lower-priority one
# is dropped. Tables beat charts beat text beat figures — i.e. structured
# content wins over decoration.
_REGION_PRIORITY: dict[RegionType, int] = {
    RegionType.TABLE_BORDERED:   100,
    RegionType.TABLE_BORDERLESS:  95,
    RegionType.FORM:              90,
    RegionType.CHART:             80,
    RegionType.DIAGRAM:           75,
    RegionType.TEXT:              50,
    RegionType.FIGURE:            30,
    RegionType.HEADER:            10,
    RegionType.FOOTER:            10,
    RegionType.COMPLEX:            5,
}


# ── Base class ───────────────────────────────────────────────────────────────

class LayoutDetector(ABC):
    """Detect regions on a single page. Implementations may use PyMuPDF,
    PP-Structure, DocLayout-YOLO, Table Transformer detection, or any
    other vision model. The router treats every detector identically.
    """

    name: str = "abstract"

    @abstractmethod
    def detect(self, pdf_path: str, page_num: int) -> list[Region]:
        """Return regions on the 1-based ``page_num`` of ``pdf_path``."""


# ── Heuristic synthesiser ────────────────────────────────────────────────────

class HeuristicLayoutDetector(LayoutDetector):
    """Synthesise regions from already-produced extractor outputs.

    Reads (when available):
      - ``<pages_dir>/json/page_NNN.json``     → text-block regions
      - ``<tables_dir>/json/tbl_pNNN_*.json``  → TABLE_BORDERED / TABLE_BORDERLESS
      - ``<vision_dir>/json/img_pNNN_*.json``  → CHART regions
      - PyMuPDF ``page.get_image_rects(...)``  → FIGURE regions
      - PyMuPDF ``page.get_text("blocks")``    → TEXT regions

    Returns regions ordered top-to-bottom, left-to-right (the router
    re-orders by column afterwards). Overlap-resolves so a table region
    eats the text blocks that sit inside its bbox — this matters
    because pdf_parser's layout pass extracts table cell text as
    individual blocks that would otherwise double-count.
    """

    name = "heuristic"

    def __init__(
        self,
        pages_dir:  str | None = None,
        tables_dir: str | None = None,
        vision_dir: str | None = None,
    ) -> None:
        self.pages_dir  = pages_dir
        self.tables_dir = tables_dir
        self.vision_dir = vision_dir

    def detect(self, pdf_path: str, page_num: int) -> list[Region]:
        regions: list[Region] = []
        regions.extend(self._tables_from_disk(page_num))
        regions.extend(self._charts_from_disk(page_num))
        regions.extend(self._image_rects(pdf_path, page_num,
                                          existing_bboxes=[r.bbox for r in regions]))
        regions.extend(self._text_blocks(pdf_path, page_num,
                                          existing_bboxes=[r.bbox for r in regions]))
        regions = _resolve_overlaps(regions)
        regions = _classify_header_footer(regions, pdf_path, page_num)
        # Re-number region_ids stable to top-to-bottom order; final reading
        # order is assigned by the router after column clustering.
        regions.sort(key=lambda r: (r.bbox[1], r.bbox[0]))
        for i, r in enumerate(regions):
            r.region_id = f"p{page_num:03d}_r{i:02d}"
        return regions

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _tables_from_disk(self, page_num: int) -> list[Region]:
        if not self.tables_dir:
            return []
        glob_pat = os.path.join(self.tables_dir, "json",
                                 f"tbl_p{page_num:03d}_*.json")
        out: list[Region] = []
        for path in sorted(glob.glob(glob_pat)):
            try:
                with open(path, encoding="utf-8") as f:
                    payload = json.load(f)
            except Exception as exc:
                warnings.warn(f"[region_router/heuristic] table {path}: {exc}")
                continue
            method = payload.get("extraction_method") or ""
            rtype = (RegionType.TABLE_BORDERLESS
                     if method in ("borderless_cluster", "camelot_stream")
                     else RegionType.TABLE_BORDERED)
            bbox = payload.get("bbox") or [0, 0, 0, 0]
            out.append(Region(
                region_id   = f"p{page_num:03d}_tbl",   # re-numbered later
                page_number = page_num,
                region_type = rtype,
                bbox        = [float(x) for x in bbox],
                confidence  = float(payload.get("confidence", 0.7)),
                detector    = self.name,
                extras      = {"source_path": path, "method": method},
            ))
        return out

    def _charts_from_disk(self, page_num: int) -> list[Region]:
        if not self.vision_dir:
            return []
        glob_pat = os.path.join(self.vision_dir, "json",
                                 f"img_p{page_num:03d}_*.json")
        out: list[Region] = []
        for path in sorted(glob.glob(glob_pat)):
            try:
                with open(path, encoding="utf-8") as f:
                    payload = json.load(f)
            except Exception as exc:
                warnings.warn(f"[region_router/heuristic] vision {path}: {exc}")
                continue
            vt = (payload.get("visual_type") or "").lower()
            rtype = RegionType.CHART
            if "diagram" in vt or "flow" in vt or "architecture" in vt:
                rtype = RegionType.DIAGRAM
            elif "photo" in vt or "logo" in vt:
                rtype = RegionType.FIGURE
            bbox = payload.get("bbox") or [0, 0, 0, 0]
            out.append(Region(
                region_id   = f"p{page_num:03d}_img",
                page_number = page_num,
                region_type = rtype,
                bbox        = [float(x) for x in bbox],
                confidence  = float(payload.get("confidence", 0.6)),
                detector    = self.name,
                extras      = {"source_path": path, "visual_type": vt},
            ))
        return out

    def _image_rects(
        self, pdf_path: str, page_num: int,
        existing_bboxes: list[list[float]],
    ) -> list[Region]:
        """Add FIGURE regions for embedded image rects not already covered."""
        try:
            import fitz  # noqa: PLC0415
        except ImportError:
            return []
        try:
            doc = fitz.open(pdf_path)
        except Exception:
            return []
        out: list[Region] = []
        try:
            if page_num - 1 >= len(doc):
                return []
            page = doc[page_num - 1]
            for img in page.get_images(full=True):
                try:
                    xref = img[0]
                    for rect in page.get_image_rects(xref):
                        bbox = [float(rect.x0), float(rect.y0),
                                float(rect.x1), float(rect.y1)]
                        if _bbox_area(bbox) < config.MIN_REGION_AREA_PT2:
                            continue
                        if _is_covered(bbox, existing_bboxes, iou=0.5):
                            continue
                        out.append(Region(
                            region_id   = f"p{page_num:03d}_fig",
                            page_number = page_num,
                            region_type = RegionType.FIGURE,
                            bbox        = bbox,
                            confidence  = 0.4,
                            detector    = self.name,
                        ))
                except Exception:
                    continue
        finally:
            doc.close()
        return out

    def _text_blocks(
        self, pdf_path: str, page_num: int,
        existing_bboxes: list[list[float]],
    ) -> list[Region]:
        """Use PyMuPDF's ``page.get_text("blocks")`` to enumerate text regions
        not already covered by a higher-priority region (table, chart)."""
        try:
            import fitz  # noqa: PLC0415
        except ImportError:
            return []
        try:
            doc = fitz.open(pdf_path)
        except Exception:
            return []
        out: list[Region] = []
        try:
            if page_num - 1 >= len(doc):
                return []
            page = doc[page_num - 1]
            try:
                blocks = page.get_text("blocks") or []
            except Exception:
                return []
            for block in blocks:
                # PyMuPDF block tuple: (x0, y0, x1, y1, text, block_no, block_type)
                # block_type 0 = text, 1 = image. Skip images (already done).
                if len(block) < 7 or block[6] != 0:
                    continue
                x0, y0, x1, y1, text, *_ = block
                text = (text or "").strip()
                if len(text) < config.MIN_TEXT_BLOCK_CHARS:
                    continue
                bbox = [float(x0), float(y0), float(x1), float(y1)]
                if _bbox_area(bbox) < config.MIN_REGION_AREA_PT2:
                    continue
                if _is_covered(bbox, existing_bboxes, iou=0.5):
                    continue
                out.append(Region(
                    region_id   = f"p{page_num:03d}_txt",
                    page_number = page_num,
                    region_type = RegionType.TEXT,
                    bbox        = bbox,
                    confidence  = 0.9,
                    detector    = self.name,
                    extras      = {"raw_text": text},   # provider uses this
                ))
        finally:
            doc.close()
        return out


# ── Optional / pluggable detectors ───────────────────────────────────────────

class PPStructureLayoutDetector(LayoutDetector):
    """Wrap PaddleOCR PP-Structure (V2 or V3) for layout analysis.

    PP-Structure returns rich layout output with bboxes + class labels:
    Text, Title, List, Table, Figure, etc. The integration auto-detects
    whether the installed paddleocr exposes the V3 API (``PPStructureV3``,
    paddleocr ≥ 3.0) or the V2 API (``PPStructure``, paddleocr 2.x);
    both write into the same Region schema.

    Install:
        pip install "paddleocr[layout]"
        # or for V3:
        pip install paddleocr>=3.0 paddlepaddle

    Both versions download model weights on first use to
    ``~/.paddleocr/whl/`` (~150 MB).
    """

    name = "pp_structure"

    # Map PP-Structure class labels (case-insensitive) to our RegionType.
    _LABEL_MAP: dict[str, RegionType] = {
        "text":      RegionType.TEXT,
        "title":     RegionType.TEXT,
        "list":      RegionType.TEXT,
        "table":     RegionType.TABLE_BORDERED,
        "figure":    RegionType.CHART,
        "image":     RegionType.FIGURE,
        "header":    RegionType.HEADER,
        "footer":    RegionType.FOOTER,
        "equation":  RegionType.COMPLEX,
        "formula":   RegionType.COMPLEX,
        "reference": RegionType.TEXT,
        "caption":   RegionType.TEXT,
    }

    def __init__(self, lang: str = "en", use_gpu: bool = True) -> None:
        self.lang     = lang
        self.use_gpu  = use_gpu
        self._engine: Any = None
        self._api_version: str = "unknown"

        # Eager import so the ImportError fires at construction time
        # instead of the first detect() call, letting the router fall
        # back to the heuristic detector cleanly.
        try:
            import paddleocr  # noqa: F401, PLC0415
        except ImportError as exc:                              # pragma: no cover
            raise ImportError(
                "PP-Structure requires the paddleocr layout extras.\n"
                "Install:  pip install paddleocr paddlepaddle paddleocr[layout]\n"
                f"Original ImportError: {exc}"
            ) from exc

    def _ensure_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        try:                                                    # paddleocr ≥ 3.0
            from paddleocr import PPStructureV3                 # noqa: PLC0415
            self._engine = PPStructureV3(use_gpu=self.use_gpu)
            self._api_version = "v3"
            return self._engine
        except Exception:
            pass
        try:                                                    # paddleocr 2.x
            from paddleocr import PPStructure                   # noqa: PLC0415
            self._engine = PPStructure(
                show_log=False, use_gpu=self.use_gpu, lang=self.lang,
            )
            self._api_version = "v2"
            return self._engine
        except Exception as exc:                                # pragma: no cover
            raise RuntimeError(
                "PP-Structure import succeeded but neither PPStructureV3 nor "
                f"PPStructure could be instantiated: {exc}"
            ) from exc

    def detect(self, pdf_path: str, page_num: int) -> list[Region]:
        engine = self._ensure_engine()

        # Render the page to a temp PNG. PP-Structure expects an image,
        # not a PDF page object, so we go through PyMuPDF at 200 DPI
        # (PP-Structure's training resolution).
        import os                                               # noqa: PLC0415
        import tempfile                                         # noqa: PLC0415

        import fitz                                             # noqa: PLC0415

        doc = fitz.open(pdf_path)
        try:
            if page_num - 1 >= len(doc):
                return []
            page = doc[page_num - 1]
            pix  = page.get_pixmap(matrix=fitz.Matrix(200 / 72, 200 / 72),
                                     alpha=False)
            fd, tmp = tempfile.mkstemp(prefix=f"pp_p{page_num:03d}_",
                                         suffix=".png")
            os.close(fd)
            pix.save(tmp)
            page_w_pt = float(page.rect.width)
            page_h_pt = float(page.rect.height)
            px_w      = float(pix.width)
            px_h      = float(pix.height)
        finally:
            doc.close()

        try:
            raw = engine(tmp) if self._api_version == "v2" else engine.predict(tmp)
        except Exception as exc:
            warnings.warn(f"[pp_structure] page {page_num}: predict failed — {exc}")
            return []
        finally:
            try:
                os.unlink(tmp)
            except Exception:
                pass

        # Both V2 and V3 return a list of layout items; V3 wraps in a
        # results object with .layout_det_res or similar. Normalise.
        items = _flatten_pp_structure_results(raw)

        regions: list[Region] = []
        for i, item in enumerate(items):
            label = str(item.get("label") or item.get("type") or "text").lower()
            rtype = self._LABEL_MAP.get(label, RegionType.TEXT)
            bbox_px = item.get("bbox") or item.get("box") or [0, 0, 0, 0]
            if len(bbox_px) != 4:
                continue
            # PP-Structure returns pixel coords at 200 DPI render. Convert
            # back to PDF points so downstream consumers see consistent
            # coordinates.
            sx = page_w_pt / px_w if px_w > 0 else 1.0
            sy = page_h_pt / px_h if px_h > 0 else 1.0
            bbox = [float(bbox_px[0]) * sx, float(bbox_px[1]) * sy,
                    float(bbox_px[2]) * sx, float(bbox_px[3]) * sy]
            regions.append(Region(
                region_id   = f"p{page_num:03d}_pp{i:02d}",
                page_number = page_num,
                region_type = rtype,
                bbox        = bbox,
                confidence  = float(item.get("score")
                                     or item.get("confidence") or 0.6),
                detector    = f"{self.name}_{self._api_version}",
                extras      = {"pp_label": label},
            ))
        return regions


class DocLayoutYOLODetector(LayoutDetector):
    """DocLayout-YOLO (opendatalab/DocLayout-YOLO).

    Strong per-region recall on financial reports, scientific PDFs,
    invoices, and forms. The PRIMARY layout detector in the
    enterprise architecture spec.

    Install:
        pip install doclayout-yolo huggingface-hub
        # weights auto-downloaded from HuggingFace on first call:
        #   juliozhao/DocLayout-YOLO-DocStructBench
        #   (or pass weights_path to use a local file)

    Hardware:
        - ~600 MB model + 1 GB VRAM working set
        - ~80-200 ms / page on RTX 3060+ class GPU

    DocLayout-YOLO's class set is:
        0 title         1 plain text   2 abandon (header/footer)
        3 figure        4 figure_caption
        5 table         6 table_caption  7 table_footnote
        8 isolate_formula  9 formula_caption
    """

    name = "doclayout_yolo"

    _CLASS_MAP: dict[int, RegionType] = {
        0:  RegionType.TEXT,          # title
        1:  RegionType.TEXT,          # plain text
        2:  RegionType.HEADER,        # abandon (page header/footer)
        3:  RegionType.CHART,         # figure (chart or image — refined later)
        4:  RegionType.TEXT,          # figure_caption
        5:  RegionType.TABLE_BORDERED,
        6:  RegionType.TEXT,          # table_caption
        7:  RegionType.TEXT,          # table_footnote
        8:  RegionType.COMPLEX,       # isolate_formula
        9:  RegionType.TEXT,          # formula_caption
    }

    def __init__(
        self,
        weights_path:   str | None = None,
        device:         str = "cuda",
        conf_threshold: float = 0.30,
        imgsz:          int = 1024,
        hf_repo_id:     str = "juliozhao/DocLayout-YOLO-DocStructBench",
        hf_filename:    str = "doclayout_yolo_docstructbench_imgsz1024.pt",
    ) -> None:
        # Eager import so a missing dep fails at construction time and
        # the router can fall back to the heuristic detector.
        try:
            from doclayout_yolo import YOLOv10  # noqa: F401, PLC0415
        except ImportError as exc:                              # pragma: no cover
            raise ImportError(
                "DocLayout-YOLO is not installed.\n"
                "Install:  pip install doclayout-yolo huggingface-hub\n"
                f"Original ImportError: {exc}"
            ) from exc

        self.device         = device
        self.conf_threshold = float(conf_threshold)
        self.imgsz          = int(imgsz)
        self._weights_path  = weights_path
        self._hf_repo_id    = hf_repo_id
        self._hf_filename   = hf_filename
        self._model: Any    = None

    def _ensure_weights(self) -> str:
        if self._weights_path and os.path.isfile(self._weights_path):
            return self._weights_path
        try:
            from huggingface_hub import hf_hub_download  # noqa: PLC0415
        except ImportError as exc:                              # pragma: no cover
            raise ImportError(
                "huggingface-hub is required to auto-download DocLayout-YOLO "
                "weights.\nInstall:  pip install huggingface-hub\n"
                "Or pass weights_path= to bypass the download."
            ) from exc
        path = hf_hub_download(repo_id=self._hf_repo_id,
                                filename=self._hf_filename)
        self._weights_path = path
        return path

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        from doclayout_yolo import YOLOv10                     # noqa: PLC0415
        weights = self._ensure_weights()
        self._model = YOLOv10(weights)
        return self._model

    def detect(self, pdf_path: str, page_num: int) -> list[Region]:
        # Render at 1024 px short-side to match DocLayout-YOLO's training
        # resolution. PyMuPDF gives us the rasterized page; we then send
        # the path to YOLOv10.predict so the library handles preprocessing.
        import tempfile                                         # noqa: PLC0415

        import fitz                                             # noqa: PLC0415

        doc = fitz.open(pdf_path)
        try:
            if page_num - 1 >= len(doc):
                return []
            page = doc[page_num - 1]
            # Scale so the short side ~ imgsz (= 1024 default).
            short_pt = min(page.rect.width, page.rect.height)
            zoom = self.imgsz / short_pt if short_pt > 0 else 2.0
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            fd, tmp = tempfile.mkstemp(prefix=f"dlyolo_p{page_num:03d}_",
                                         suffix=".png")
            os.close(fd)
            pix.save(tmp)
            page_w_pt = float(page.rect.width)
            page_h_pt = float(page.rect.height)
            px_w      = float(pix.width)
            px_h      = float(pix.height)
        finally:
            doc.close()

        try:
            model = self._ensure_model()
            results = model.predict(
                tmp, imgsz=self.imgsz, conf=self.conf_threshold,
                device=self.device, verbose=False,
            )
        except Exception as exc:
            warnings.warn(
                f"[doclayout_yolo] page {page_num}: predict failed — {exc}"
            )
            return []
        finally:
            try:
                os.unlink(tmp)
            except Exception:
                pass

        regions: list[Region] = []
        if not results:
            return regions

        # ultralytics-style results: list of Results objects; .boxes.xyxy /
        # .boxes.conf / .boxes.cls
        for res in results:
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            xyxy = getattr(boxes, "xyxy", None)
            confs = getattr(boxes, "conf", None)
            classes = getattr(boxes, "cls", None)
            if xyxy is None or confs is None or classes is None:
                continue
            try:
                xyxy_list   = xyxy.cpu().tolist()
                confs_list  = confs.cpu().tolist()
                cls_list    = [int(c) for c in classes.cpu().tolist()]
            except Exception:
                xyxy_list  = list(xyxy)
                confs_list = list(confs)
                cls_list   = list(classes)

            sx = page_w_pt / px_w if px_w > 0 else 1.0
            sy = page_h_pt / px_h if px_h > 0 else 1.0
            for i, (xy, conf, cls_id) in enumerate(zip(xyxy_list, confs_list, cls_list)):
                x0, y0, x1, y1 = xy[:4]
                bbox = [float(x0) * sx, float(y0) * sy,
                        float(x1) * sx, float(y1) * sy]
                rtype = self._CLASS_MAP.get(int(cls_id), RegionType.TEXT)
                regions.append(Region(
                    region_id   = f"p{page_num:03d}_yolo{i:02d}",
                    page_number = page_num,
                    region_type = rtype,
                    bbox        = bbox,
                    confidence  = float(conf),
                    detector    = self.name,
                    extras      = {"yolo_cls": int(cls_id)},
                ))
        return regions


# ── LiteParse layout detector ────────────────────────────────────────────────

class LiteParseLayoutDetector(LayoutDetector):
    """Use the LiteParse Node.js CLI as the layout detector.

    LiteParse (github.com/run-llama/liteparse) is a fast, fully-local
    PDF parser. We invoke its ``lit parse`` command once per PDF and
    consume the per-page JSON output it produces.

    Region mapping
    ──────────────
    LiteParse block kind  →  RegionType
        text / paragraph  →  TEXT
        heading / title   →  TEXT      (HEADING is a block_index concept,
                                         not RegionType; the heuristic
                                         post-pass in block_index promotes
                                         these where needed)
        list              →  TEXT
        table             →  TABLE_BORDERED  (we don't yet distinguish
                                              borderless from LiteParse
                                              output — every table comes
                                              in as bordered, and the
                                              providers can override
                                              after inspecting cell
                                              structure)
        chart / graph     →  CHART
        figure / image    →  FIGURE
        caption           →  TEXT
        header / footer   →  HEADER / FOOTER

    Install
    ───────
        npm install -g liteparse
        # or set LITEPARSE_BIN to a vendored path
        python -m liteparse_engine.run_engine --check-binary

    Failure modes
    ─────────────
    - Binary missing  → ``ImportError`` at construction time; pipeline
                        falls back to the heuristic detector.
    - Per-PDF failure → ``detect()`` returns ``[]`` for that page; the
                        heuristic detector wins by default fallback at
                        the router level.

    Per-PDF caching makes ``detect()`` O(1) after the first call on a
    given PDF — the first call triggers the subprocess and caches every
    page; subsequent calls just read the cache.
    """

    name = "liteparse"

    # LiteParseKind → RegionType. Keep aligned with
    # liteparse_engine.models.LiteParseKind constants.
    _KIND_MAP: dict[str, RegionType] = {
        "text":     RegionType.TEXT,
        "heading":  RegionType.TEXT,
        "title":    RegionType.TEXT,
        "list":     RegionType.TEXT,
        "table":    RegionType.TABLE_BORDERED,
        "chart":    RegionType.CHART,
        "figure":   RegionType.FIGURE,
        "caption":  RegionType.TEXT,
        "footnote": RegionType.TEXT,
        "header":   RegionType.HEADER,
        "footer":   RegionType.FOOTER,
    }

    def __init__(
        self,
        output_dir: str | None = None,
        lit_flags:  list[str] | None = None,
        verbose:    bool = False,
    ) -> None:
        # Eager import + binary probe so missing-binary surfaces at
        # construction time. Router falls back to heuristic if this
        # raises ImportError.
        try:
            from liteparse_engine import is_available  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "liteparse_engine module not importable: "
                f"{exc}"
            ) from exc
        if not is_available():
            raise ImportError(
                "LiteParse binary not found. Install with:\n"
                "  npm install -g liteparse\n"
                "Or set LITEPARSE_BIN to the absolute path of `lit`."
            )
        self.output_dir = output_dir
        self.lit_flags  = list(lit_flags) if lit_flags else None
        self.verbose    = verbose
        # Per-instance memoisation: pdf_path -> {page_num: LiteParsePage}
        self._page_cache: dict[str, dict[int, Any]] = {}

    def _pages_for_pdf(self, pdf_path: str) -> dict[int, Any]:
        """Run LiteParse on this PDF (once) and return the page map."""
        if pdf_path in self._page_cache:
            return self._page_cache[pdf_path]

        from liteparse_engine import (                     # noqa: PLC0415
            parse_result, run_liteparse,
        )
        result = run_liteparse(
            pdf_path   = pdf_path,
            output_dir = self.output_dir,
            lit_flags  = self.lit_flags,
            verbose    = self.verbose,
        )
        if not result.ok():
            warnings.warn(
                f"[region_router/liteparse] {result.status}: {result.error}"
            )
            self._page_cache[pdf_path] = {}
            return {}
        pages = parse_result(result)
        self._page_cache[pdf_path] = pages
        return pages

    def detect(self, pdf_path: str, page_num: int) -> list[Region]:
        pages = self._pages_for_pdf(pdf_path)
        page = pages.get(page_num)
        if page is None:
            return []

        regions: list[Region] = []
        # 1. Blocks → text / heading / list / caption / header / footer regions
        for i, b in enumerate(page.blocks):
            rtype = self._KIND_MAP.get(b.kind, RegionType.TEXT)
            # Skip TABLE-kind blocks here — they're emitted from page.tables
            # below to keep structured content in one place.
            if rtype == RegionType.TABLE_BORDERED:
                continue
            regions.append(Region(
                region_id   = f"p{page_num:03d}_lp{i:03d}",
                page_number = page_num,
                region_type = rtype,
                bbox        = list(b.bbox),
                confidence  = float(b.confidence),
                detector    = self.name,
                extras      = {
                    "liteparse_kind":     b.kind,
                    "liteparse_block_id": b.block_id,
                    # Pre-stash the raw text so LiteParseTextProvider doesn't
                    # need a second disk read.
                    "raw_text":           b.text,
                },
            ))

        # 2. Tables → TABLE_BORDERED regions with content already populated.
        # The matching LiteParseTableProvider just reads back from
        # ``extras["liteparse_table"]`` so we don't re-load JSON.
        for i, t in enumerate(page.tables):
            regions.append(Region(
                region_id   = f"p{page_num:03d}_lpt{i:02d}",
                page_number = page_num,
                region_type = RegionType.TABLE_BORDERED,
                bbox        = list(t.bbox),
                confidence  = float(t.confidence),
                detector    = self.name,
                extras      = {
                    "liteparse_kind":     "table",
                    "liteparse_table_id": t.table_id,
                    "liteparse_table":    t.to_dict(),
                },
            ))

        # 3. Figures not already represented as CHART/FIGURE blocks.
        # page.figures may include duplicates of CHART blocks; dedupe by bbox.
        existing_bboxes = [r.bbox for r in regions
                           if r.region_type in (RegionType.CHART,
                                                  RegionType.FIGURE)]
        for i, fig in enumerate(page.figures):
            if any(_bbox_iou(fig.bbox, b) >= 0.5 for b in existing_bboxes):
                continue
            rtype = (RegionType.CHART
                     if fig.kind == "chart" else RegionType.FIGURE)
            regions.append(Region(
                region_id   = f"p{page_num:03d}_lpf{i:02d}",
                page_number = page_num,
                region_type = rtype,
                bbox        = list(fig.bbox),
                confidence  = float(fig.confidence),
                detector    = self.name,
                extras      = {
                    "liteparse_kind":     fig.kind,
                    "liteparse_block_id": fig.block_id,
                },
            ))

        # Final sort + region_id stabilisation.
        regions.sort(key=lambda r: (r.bbox[1], r.bbox[0]))
        for i, r in enumerate(regions):
            r.region_id = f"p{page_num:03d}_lp{i:03d}"
        return regions


# ── PP-Structure result normalisation ────────────────────────────────────────

def _flatten_pp_structure_results(raw: Any) -> list[dict]:
    """Normalise V2/V3 PP-Structure output into ``[{label, bbox, score}]``.

    V2 returns a list of dicts directly. V3 returns a wrapper object
    with ``layout_det_res`` (or ``layout_res``) containing a list of
    items. We accept both shapes and tolerate minor key drift between
    paddleocr releases.
    """
    if raw is None:
        return []
    if isinstance(raw, list):
        # V2 path or list of pages
        items: list[dict] = []
        for r in raw:
            if isinstance(r, dict):
                # V2 dict: keys "type", "bbox", "img", "res", ...
                items.append(r)
            elif hasattr(r, "to_dict"):
                items.extend(_flatten_pp_structure_results(r.to_dict()))
            elif hasattr(r, "__dict__"):
                items.extend(_flatten_pp_structure_results(r.__dict__))
        return items
    if isinstance(raw, dict):
        for key in ("layout_det_res", "layout_res", "results", "items"):
            if key in raw and isinstance(raw[key], list):
                return list(raw[key])
        # V3 single-page result with explicit "type" and "bbox".
        if "bbox" in raw or "box" in raw:
            return [raw]
    return []


# ── Overlap resolution + utility geometry ────────────────────────────────────

def _bbox_area(bbox: list[float]) -> float:
    if len(bbox) != 4:
        return 0.0
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _bbox_iou(a: list[float], b: list[float]) -> float:
    """Standard IoU on [x0, y0, x1, y1] rectangles."""
    if len(a) != 4 or len(b) != 4:
        return 0.0
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = _bbox_area(a) + _bbox_area(b) - inter
    return inter / union if union > 0 else 0.0


def _is_covered(
    bbox: list[float], existing: list[list[float]], iou: float = 0.5,
) -> bool:
    """True if ``bbox`` overlaps any of ``existing`` by ≥ ``iou``."""
    return any(_bbox_iou(bbox, e) >= iou for e in existing)


def _resolve_overlaps(regions: list[Region]) -> list[Region]:
    """Drop lower-priority regions that overlap a higher-priority region
    by more than ``OVERLAP_IOU_THRESHOLD``. This is what keeps table cells
    from leaking as separate TEXT regions on the same page."""
    if not regions:
        return regions
    # Sort by priority descending so the first survivor wins.
    regions = sorted(
        regions,
        key=lambda r: (
            -_REGION_PRIORITY.get(r.region_type, 0),
            r.bbox[1] if r.bbox else 0.0,
        ),
    )
    kept: list[Region] = []
    for r in regions:
        if any(_bbox_iou(r.bbox, k.bbox) >= config.OVERLAP_IOU_THRESHOLD
               for k in kept):
            continue
        kept.append(r)
    return kept


def _classify_header_footer(
    regions: list[Region], pdf_path: str, page_num: int,
) -> list[Region]:
    """Reclassify small TEXT regions in the top/bottom strips as HEADER/FOOTER.
    Helps the router strip running titles before assigning reading order."""
    try:
        import fitz  # noqa: PLC0415
        doc = fitz.open(pdf_path)
    except Exception:
        return regions
    try:
        if page_num - 1 >= len(doc):
            return regions
        page = doc[page_num - 1]
        page_h = float(page.rect.height)
    finally:
        doc.close()

    header_y = page_h * config.HEADER_BAND_FRAC
    footer_y = page_h * (1.0 - config.FOOTER_BAND_FRAC)
    for r in regions:
        if r.region_type != RegionType.TEXT:
            continue
        if r.bbox[3] <= header_y:
            r.region_type = RegionType.HEADER
        elif r.bbox[1] >= footer_y:
            r.region_type = RegionType.FOOTER
    return regions


# Re-exported for the page classifier mapping in router.py — keeps the import
# story simple for downstream consumers.
__all__ = [
    "LayoutDetector",
    "HeuristicLayoutDetector",
    "PPStructureLayoutDetector",
    "DocLayoutYOLODetector",
    "LiteParseLayoutDetector",
    "PAGE_TYPE_TO_REGION",
]
