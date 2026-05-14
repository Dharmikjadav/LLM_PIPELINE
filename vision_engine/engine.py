"""
VisionEngine — main orchestrator for Step 8: Vision Understanding Engine.

Per-image pipeline
──────────────────
1. Skip images that are too small to be meaningful.
2. Rule-based visual type classification → visual_hint.
3. If Ollama available:
     a. Build prompt (model-specific template + hint).
     b. Send image + prompt to Ollama vision model.
     c. Parse JSON response → apply to ImageAnalysis.
   Else:
     Build minimal rule-based ImageAnalysis.
4. Extract keywords for tree search.
5. Assign sequential image_id and save JSON.

Source modes
────────────
- all_pages.json (pdf_parser output) → reads image metadata from each page
- PDF path directly → extracts images on-the-fly via pdf_parser extractor
- Single image path → analyse one image with optional query

Error isolation: each image wrapped in try/except so one bad image never
aborts a 300-page document.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from vision_engine import config
from vision_engine.detectors.visual_detector import classify_visual_type, get_visual_hint


# Vision parallelism — concurrency proportional to model size and target
# GPU. Defaults sized for a 16 GB RTX-class card (5070 Ti class):
#   small models (~2 GB):   4 workers — 4×2GB = 8GB, leaves ~8GB headroom
#   large models (~7-13GB): 2 workers — overlap render+inference safely
# Halve these for 8 GB cards, set to 1 each for CPU-only.
MAX_VISION_WORKERS_SMALL = 4
MAX_VISION_WORKERS_LARGE = 2
_SMALL_VISION_MODELS = (
    "moondream", "bakllava", "llava-phi3",
    "qwen2.5vl:3b", "minicpm-v",
)


def _vision_workers(model_name: str) -> int:
    """Pick a worker count based on the active vision model."""
    name = (model_name or "").lower()
    if any(small in name for small in _SMALL_VISION_MODELS):
        return MAX_VISION_WORKERS_SMALL
    return MAX_VISION_WORKERS_LARGE  # llava, llama3.2-vision on 16GB+ GPU
from vision_engine.models.image_analysis import ImageAnalysis
from vision_engine.processors.keyword_extractor import extract_keywords
from vision_engine.processors.result_parser import (
    apply_to_analysis,
    merge_ocr_into_analysis,
    parse_vision_response,
)
from vision_engine.utils.file_io import ensure_dirs, save_analysis_json, save_combined_json
from vision_engine.utils.image_utils import is_too_small
from vision_engine.vision.ollama_vision import OllamaVisionClient


class VisionEngine:
    """Fully local multimodal visual understanding engine."""

    def __init__(
        self,
        model: str = config.OLLAMA_MODEL,
        host: str = config.OLLAMA_HOST,
        timeout: int = config.OLLAMA_TIMEOUT,
        use_llm: bool = True,
    ) -> None:
        self.client  = OllamaVisionClient(model=model, host=host, timeout=timeout)
        self.use_llm = use_llm and self.client.is_available()
        # Track tempdirs created by source loaders so we can clean them up
        # after analyze() finishes. Each prior run leaked /tmp/vision_imgs_*
        # / /tmp/vision_render_* directories that accumulated indefinitely.
        self._tmp_dirs: list[str] = []
        if use_llm and not self.use_llm:
            warnings.warn(
                f"[VisionEngine] Ollama model '{model}' not available at {host}. "
                "Vision summaries will be skipped (rule-based fallback only)."
            )

    def _cleanup_tmp_dirs(self) -> None:
        """Remove any tempdirs accumulated during analyze()."""
        while self._tmp_dirs:
            d = self._tmp_dirs.pop()
            shutil.rmtree(d, ignore_errors=True)

    # ── Main entry points ─────────────────────────────────────────────────────

    def analyze(
        self,
        source: str,
        pages: list[int] | None = None,
        output_dir: str = config.VISION_OUTPUT_DIR,
        verbose: bool = False,
    ) -> list[ImageAnalysis]:
        """Analyse all images in a document and return structured results.

        Args:
            source:     Path to either:
                        - ``all_pages.json`` from pdf_parser output, OR
                        - a ``.pdf`` file (images extracted on-the-fly).
            pages:      1-based page numbers to process. None = all pages.
            output_dir: Root directory for JSON output.
            verbose:    Print per-image progress.

        Returns:
            List of ImageAnalysis objects (one per successfully analysed image).
        """
        json_dir, _ = ensure_dirs(output_dir)

        try:
            if source.lower().endswith(".json"):
                image_metas = self._load_from_json(source, pages)
            else:
                image_metas = self._load_from_pdf(source, pages, verbose)

            if not image_metas:
                if verbose:
                    print("[VisionEngine] No images found.")
                return []

            if verbose:
                mode = "Ollama vision" if self.use_llm else "OCR-only"
                print(f"[VisionEngine] {len(image_metas)} image(s) to analyse — mode: {mode}")

            all_analyses: list[ImageAnalysis] = []
            global_idx = 0

            for meta in image_metas:
                try:
                    analysis = self._analyse_image(meta, global_idx, verbose)
                except Exception as exc:
                    img_path = meta.get("path", "?")
                    warnings.warn(f"[VisionEngine] image {img_path} failed: {exc}")
                    continue

                if analysis is None:
                    continue

                analysis.image_id = f"img_{analysis.page_number:03d}_{global_idx:03d}"
                global_idx += 1
                save_analysis_json(analysis, json_dir)
                all_analyses.append(analysis)

                if verbose:
                    print(f"  {analysis.image_id}  p.{analysis.page_number}  "
                          f"{analysis.visual_type}  conf={analysis.confidence:.2f}  "
                          f"{analysis.analysis_method}")

            save_combined_json(all_analyses, json_dir)

            if verbose:
                print(f"[VisionEngine] Done — {len(all_analyses)} image(s) → {json_dir}/")

            return all_analyses
        finally:
            # Drop /tmp/vision_imgs_* dirs created by source loaders. The
            # PNGs have already been read + base64-encoded into Ollama
            # responses; nothing references them after this point.
            self._cleanup_tmp_dirs()

    def analyze_single(
        self,
        image_path: str,
        page_number: int = 0,
        bbox: list[float] | None = None,
        width: int = 0,
        height: int = 0,
        verbose: bool = False,
    ) -> ImageAnalysis | None:
        """Analyse a single image file and return its analysis.

        Args:
            image_path:  Absolute path to the PNG/JPEG image.
            page_number: Page this image came from (optional metadata).
            bbox:        [x0, y0, x1, y1] in PDF points (optional).
            width:       Image width in pixels (0 = auto-detect).
            height:      Image height in pixels (0 = auto-detect).
            verbose:     Print progress.

        Returns:
            ImageAnalysis or None if the image is too small or fails.
        """
        if not width or not height:
            try:
                from vision_engine.utils.image_utils import get_image_dimensions  # noqa: PLC0415
                width, height = get_image_dimensions(image_path)
            except Exception:
                width, height = 0, 0

        meta: dict[str, Any] = {
            "path":   image_path,
            "bbox":   bbox or [0.0, 0.0, 0.0, 0.0],
            "width":  width,
            "height": height,
            "index":  0,
            "_page":  page_number,
        }
        return self._analyse_image(meta, 0, verbose)

    def ask(
        self,
        image_path: str,
        question: str,
    ) -> str:
        """Ask a specific question about an image using the vision model.

        Args:
            image_path: Path to the image file.
            question:   Free-form question (e.g. "Which region had highest growth?").

        Returns:
            Answer string from the model, or "" if Ollama is unavailable.
        """
        if not self.use_llm:
            return ""
        return self.client.ask_about_image(image_path, question)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _analyse_image(
        self,
        meta: dict[str, Any],
        idx: int,
        verbose: bool,
    ) -> ImageAnalysis | None:
        """Run the full per-image pipeline and return a populated ImageAnalysis."""
        path        = meta.get("path", "")
        page_num    = meta.get("_page", meta.get("page_number", 0))
        width       = meta.get("width", 0)
        height      = meta.get("height", 0)

        if not path:
            return None

        # Skip tiny images.
        if is_too_small(width, height):
            if verbose:
                print(f"  skip (too small {width}×{height}): {Path(path).name}")
            return None

        # Build the analysis shell.
        analysis = ImageAnalysis.from_image_meta(meta, page_num, idx)

        # OCR text is fed to the vision LLM as a context hint — chart / table
        # images often contain small numeric labels that the multimodal model
        # mis-reads, but PaddleOCR catches reliably. Best-effort: an OCR
        # failure here just leaves ocr_text empty.
        #
        # Skip OCR for visuals where dimensions alone fix the type (logo /
        # signature / tall photo). PaddleOCR is the most expensive per-image
        # CPU cost in this path — skipping it on these saves ~3-10 s per
        # image in financial reports that pack a dozen partner logos per
        # page.
        from vision_engine.detectors.visual_detector import classify_no_ocr  # noqa: PLC0415
        pre_type = classify_no_ocr(width, height)
        if pre_type is None:
            try:
                from vision_engine.ocr.visual_ocr import extract_text_from_image  # noqa: PLC0415
                analysis.ocr_text = (extract_text_from_image(path) or "").strip()
            except Exception:
                analysis.ocr_text = ""
        else:
            analysis.ocr_text = ""

        # ── Rule-based type classification ────────────────────────────────────
        if pre_type is not None:
            visual_type = pre_type
        else:
            visual_type = classify_visual_type(path, width, height, analysis.ocr_text)
        analysis.visual_type = visual_type
        visual_hint = get_visual_hint(visual_type)

        # ── Ollama vision analysis ────────────────────────────────────────────
        if self.use_llm:
            raw = self.client.analyze_image(
                image_path=path,
                visual_hint=visual_hint,
                ocr_text=analysis.ocr_text,
            )
            if not raw:
                warnings.warn(
                    f"[VisionEngine] page {page_num} {Path(path).name}: vision "
                    f"model '{self.client.model}' returned empty response — "
                    f"falling back to OCR."
                )
            else:
                parsed = parse_vision_response(raw)
                if parsed:
                    apply_to_analysis(analysis, parsed, self.client.model)
                    # Cap confidence by method ceiling.
                    analysis.confidence = min(
                        analysis.confidence,
                        config.METHOD_CONFIDENCE["ollama_vision"],
                    )
                else:
                    warnings.warn(
                        f"[VisionEngine] page {page_num} {Path(path).name}: "
                        f"vision returned unparseable content "
                        f"(first 120 chars: {raw[:120]!r})."
                    )

        # ── OCR fallback fill ─────────────────────────────────────────────────
        merge_ocr_into_analysis(analysis)

        # If still no summary and no OCR: mark as rule_based with low confidence.
        if not analysis.summary:
            analysis.summary = f"Image type: {visual_type}."
            analysis.analysis_method = "rule_based"
            analysis.confidence = config.METHOD_CONFIDENCE["rule_based"]

        # ── Keywords ──────────────────────────────────────────────────────────
        extract_keywords(analysis)

        # ── Metadata completion ───────────────────────────────────────────────
        analysis.metadata.setdefault("width", width)
        analysis.metadata.setdefault("height", height)
        if width and height:
            analysis.metadata["aspect_ratio"] = round(width / height, 3)

        return analysis

    # ── Page-render mode (captures vector graphics / donut charts) ───────────

    def analyze_pdf_rendered(
        self,
        pdf_path: str,
        pages: list[int] | None = None,
        output_dir: str = config.VISION_OUTPUT_DIR,
        verbose: bool = False,
    ) -> list[ImageAnalysis]:
        """Render each PDF page as a full bitmap and analyse with the vision LLM.

        Unlike analyze(), which only processes embedded raster images, this method
        renders the ENTIRE page (including vector graphics such as donut charts,
        bar charts, and diagrams) and sends the render to Ollama.

        Args:
            pdf_path:   Path to the PDF file.
            pages:      1-based page numbers to render. None = all pages.
            output_dir: Root directory for JSON output.
            verbose:    Print per-page progress.

        Returns:
            List of ImageAnalysis objects (one per rendered page that has visuals).
        """
        try:
            import fitz  # noqa: PLC0415
        except ImportError:
            warnings.warn("[VisionEngine] PyMuPDF not installed — cannot render pages.")
            return []

        json_dir, _ = ensure_dirs(output_dir)

        # Open once just to count pages; each worker opens its own copy
        # (PyMuPDF Document is not thread-safe).
        probe = fitz.open(pdf_path)
        total = len(probe)
        probe.close()
        page_nums = [p for p in (pages if pages else range(1, total + 1))
                     if 1 <= p <= total]

        workers = _vision_workers(getattr(self, "model", "") or
                                   getattr(self.client, "model", ""))
        if verbose:
            mode = "Ollama vision" if self.use_llm else "OCR-only"
            print(f"[VisionEngine] Rendering {len(page_nums)} page(s) from "
                  f"{pdf_path} — mode: {mode}, workers: {workers}")

        tmp_dir = tempfile.mkdtemp(prefix="vision_render_")
        try:
            results: dict[int, ImageAnalysis] = {}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(self._render_and_analyse,
                                pdf_path, page_num, tmp_dir, json_dir, verbose): page_num
                    for page_num in page_nums
                }
                for fut in as_completed(futures):
                    page_num = futures[fut]
                    try:
                        analysis = fut.result()
                        if analysis is not None:
                            results[page_num] = analysis
                    except Exception as exc:
                        warnings.warn(
                            f"[VisionEngine] render page {page_num} failed: {exc}"
                        )

            # Stitch into the original page order so output is deterministic.
            all_analyses: list[ImageAnalysis] = [
                results[p] for p in page_nums if p in results
            ]
            save_combined_json(all_analyses, json_dir)

            if verbose:
                print(f"[VisionEngine] Render done — {len(all_analyses)} page(s) → {json_dir}/")

            return all_analyses
        finally:
            # Rendered PNGs aren't needed after parsing — drop them so
            # repeated runs don't accumulate /tmp/vision_render_*.
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _render_and_analyse(
        self,
        pdf_path: str,
        page_num: int,
        tmp_dir: str,
        json_dir: str,
        verbose: bool,
    ) -> "ImageAnalysis | None":
        """Thread-safe per-page worker: open own fitz.Document, render, analyse, save."""
        import fitz  # noqa: PLC0415
        # Try the shared cache first — saves the get_pixmap() call on repeat
        # runs (and eventually shares with pdf_parser's OCR-path renders).
        # Cache lives under the same output dir tree as vision_engine output
        # so a corpus that already rendered for OCR doesn't re-render here.
        cached_path: str | None = None
        try:
            from pdf_parser.utils.render_cache import cached_render, render_cache_dir  # noqa: PLC0415
            # Derive a cache dir that sits next to the vision output's root
            # ("vision_engine/output/_render_cache"); tmp_dir is per-run so
            # we can't reuse it for persistent caching.
            persistent_cache_dir = render_cache_dir(config.VISION_OUTPUT_DIR)
            cached_path = cached_render(
                pdf_path, page_num, zoom=1.5,
                cache_dir=persistent_cache_dir,
            )
        except Exception:
            cached_path = None

        if cached_path is not None:
            # Cache hit (or freshly populated). Read dimensions for meta.
            try:
                from PIL import Image  # noqa: PLC0415
                with Image.open(cached_path) as im:
                    width, height = im.size
            except Exception:
                width, height = 0, 0
            meta: dict = {
                "path":   cached_path,
                "bbox":   [0.0, 0.0, float(width), float(height)],
                "width":  width,
                "height": height,
                "index":  0,
                "_page":  page_num,
                "_render_mode": True,
            }
            analysis = self._analyse_rendered_page(meta, page_num, verbose)
            if analysis is None:
                return None
            analysis.image_id = f"img_p{page_num:03d}_render"
            save_analysis_json(analysis, json_dir)
            if verbose:
                kv_count = len(analysis.key_values)
                print(f"  p.{page_num:03d}  {analysis.visual_type}  "
                      f"conf={analysis.confidence:.2f}  key_values={kv_count}")
            return analysis

        # Fallback path (render_cache unavailable / disabled): legacy
        # per-page render into the run-scoped tmp_dir.
        local_doc = fitz.open(pdf_path)
        try:
            page = local_doc[page_num - 1]
            # 1.5x is enough since image_utils.load_and_encode downscales to
            # MAX_IMAGE_DIM=1024 anyway. 2.0x just produced a larger PNG
            # that got resized away — wasted encoding + base64 + transfer time.
            mat = fitz.Matrix(1.5, 1.5)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            render_path = os.path.join(tmp_dir, f"render_p{page_num:03d}.png")
            pix.save(render_path)

            meta = {
                "path":   render_path,
                "bbox":   [0.0, 0.0, float(pix.width), float(pix.height)],
                "width":  pix.width,
                "height": pix.height,
                "index":  0,
                "_page":  page_num,
                "_render_mode": True,
            }
            analysis = self._analyse_rendered_page(meta, page_num, verbose)
            if analysis is None:
                return None
            analysis.image_id = f"img_p{page_num:03d}_render"
            save_analysis_json(analysis, json_dir)
            if verbose:
                kv_count = len(analysis.key_values)
                print(f"  p.{page_num:03d}  {analysis.visual_type}  "
                      f"conf={analysis.confidence:.2f}  key_values={kv_count}")
            return analysis
        finally:
            local_doc.close()

    # ── Auto-detect visual pages before rendering ────────────────────────────

    def analyze_pdf_auto(
        self,
        pdf_path: str,
        output_dir: str = config.VISION_OUTPUT_DIR,
        pages_dir:  str | None = None,
        min_drawings: int = 15,
        min_images:   int = 1,
        verbose: bool = False,
        use_regions: bool = True,
        use_pp_structure: bool = False,
        liteparse_output_dir: str | None = None,
    ) -> list[ImageAnalysis]:
        """Detect chart / image pages first, then render and analyse only those.

        Dramatically faster than ``analyze_pdf_rendered`` on mostly-text documents
        because pure-text pages are skipped without loading the vision model.

        Region-aware mode (default): for each detected visual page, call
        ``region_extractor.extract_chart_regions`` and let
        ``best_strategy()`` pick between cropping regions or sending the full
        page. Dashboards (single region covering >70 %) stay on the full-page
        path so the new categories-prompt path can read every KPI tile;
        multi-chart pages get individual crops so each chart gets focused
        vision time.

        Args:
            pdf_path:     Path to the PDF.
            output_dir:   Root directory for JSON output.
            pages_dir:    Optional pdf_parser output directory. When provided,
                          the detector additionally skips pages whose embedded
                          image has no surrounding text (decorative photos).
                          Vector-chart pages are always kept. Also enables
                          source 1 of region extraction (pdf_parser bboxes).
            min_drawings: Vector-drawing threshold for a page to count as visual.
            min_images:   Embedded-raster-image threshold.
            verbose:      Print the detected page list before analysis.
            use_regions:  When True (default), apply per-page strategy
                          selection via region_extractor. False = legacy
                          always-full-page-render behaviour.
            use_pp_structure: Pass-through to region_extractor for the
                          PP-Structure recall booster. Off by default —
                          adds ~500 ms-1 s/page.

        Returns:
            List of ImageAnalysis objects (one per rendered visual page +
            one per cropped region on multi-chart pages).
        """
        from vision_engine.utils.visual_density import detect_visual_pages  # noqa: PLC0415

        pages = detect_visual_pages(
            pdf_path,
            min_drawings=min_drawings,
            min_images=min_images,
            pages_dir=pages_dir,
        )

        if verbose:
            preview = pages[:20]
            suffix = " ..." if len(pages) > 20 else ""
            print(f"[VisionEngine] Auto-detected {len(pages)} visual page(s): "
                  f"{preview}{suffix}")

        if not pages:
            return []

        # ── Vision-gate filter ──────────────────────────────────────────────
        # When LiteParse has already extracted text from chart regions on
        # this page with high enough confidence, skip the VLM. Falls
        # through (keeps the page) when LiteParse isn't installed or the
        # cache is absent — the gate is purely additive. Pages dropped
        # by the gate are logged with reason for diagnostics.
        #
        # IMPORTANT: ``liteparse_output_dir`` MUST be the same path the
        # upstream pre-parse stage wrote to. The default
        # ``liteparse_engine/output`` is project-root-relative and will
        # silently miss the cache in corpus mode. ``run_pipeline.py``
        # passes the corpus-aware path; standalone callers should too.
        try:
            from vision_engine.vision_gate import should_call_vision  # noqa: PLC0415
            if verbose:
                cache_label = (liteparse_output_dir
                               or "(default liteparse_engine/output)")
                print(f"[VisionEngine] vision_gate active "
                      f"(liteparse_cache={cache_label})")
            gated_pages: list[int] = []
            skipped: list[tuple[int, str]] = []
            for pn in pages:
                call_vision, reason = should_call_vision(
                    page_num=pn, pdf_path=pdf_path,
                    liteparse_output_dir=liteparse_output_dir,
                )
                if call_vision:
                    gated_pages.append(pn)
                else:
                    skipped.append((pn, reason))
            if skipped and verbose:
                # Group by reason for a compact log line.
                from collections import Counter      # noqa: PLC0415
                reason_counts = Counter(r for _, r in skipped)
                print(f"[VisionEngine] vision_gate skipped {len(skipped)} "
                      f"page(s): {dict(reason_counts)}")
                # Surface the unexpected "no_liteparse_coverage" case
                # explicitly — it's the symptom of a wiring bug (gate
                # ran before LiteParse, or cache path mismatch).
                no_cov = reason_counts.get("no_liteparse_coverage", 0)
                if no_cov and no_cov == len(pages):
                    print(f"[VisionEngine] WARNING: vision_gate had "
                          f"no_liteparse_coverage on ALL {no_cov} page(s). "
                          f"Either LiteParse hasn't run, or the cache "
                          f"path doesn't match. Vision will run on every "
                          f"page (gate is effectively a no-op).")
            pages = gated_pages
        except ImportError:
            # vision_gate module missing — proceed without gating.
            pass
        except Exception as exc:
            warnings.warn(
                f"[VisionEngine] vision_gate failed ({exc}); proceeding "
                f"with all {len(pages)} pages.")

        if not pages:
            return []

        if not use_regions:
            return self.analyze_pdf_rendered(
                pdf_path=pdf_path, pages=pages,
                output_dir=output_dir, verbose=verbose,
            )

        # Region-aware path: partition pages into full-page-render vs
        # region-crop based on per-page region analysis. Dashboards (one
        # big region) go through the new categories-prompt full-page path;
        # multi-chart pages get individual region crops.
        from vision_engine.region_extractor import (  # noqa: PLC0415
            extract_chart_regions, best_strategy,
        )
        try:
            import fitz  # noqa: PLC0415
        except ImportError:
            warnings.warn("[VisionEngine] PyMuPDF not installed — cannot region-extract.")
            return self.analyze_pdf_rendered(
                pdf_path=pdf_path, pages=pages,
                output_dir=output_dir, verbose=verbose,
            )

        full_page_pages: list[int] = []
        region_metas: list[dict[str, Any]] = []
        # Open the PDF once for region extraction across all pages.
        fdoc = fitz.open(pdf_path)
        try:
            for pn in pages:
                crops = extract_chart_regions(
                    pdf_path, pn,
                    pages_dir=pages_dir,
                    output_dir=output_dir,
                    fitz_doc=fdoc,
                    use_pp_structure=use_pp_structure,
                )
                strategy = best_strategy(crops)
                if verbose:
                    if strategy == "regions":
                        print(f"  p.{pn:03d}  regions={len(crops)}  "
                              f"top_cov={crops[0].coverage_ratio:.2f}")
                    else:
                        first_cov = crops[0].coverage_ratio if crops else 0.0
                        print(f"  p.{pn:03d}  full_page  "
                              f"first_cov={first_cov:.2f}")
                if strategy == "regions":
                    region_metas.extend(c.to_meta() for c in crops)
                else:
                    full_page_pages.append(pn)
        finally:
            fdoc.close()

        all_analyses: list[ImageAnalysis] = []

        # Full-page renders for dashboards + unclusterable pages.
        if full_page_pages:
            all_analyses.extend(self.analyze_pdf_rendered(
                pdf_path=pdf_path, pages=full_page_pages,
                output_dir=output_dir, verbose=verbose,
            ))

        # Region-level analysis: feed crops through the existing
        # _analyse_image path, which uses the chart-style prompt.
        if region_metas:
            if verbose:
                print(f"[VisionEngine] Analysing {len(region_metas)} chart region(s)")
            json_dir, _ = ensure_dirs(output_dir)
            try:
                global_idx = 0
                for meta in region_metas:
                    try:
                        analysis = self._analyse_image(meta, global_idx, verbose)
                    except Exception as exc:
                        warnings.warn(
                            f"[VisionEngine] region {meta.get('path','?')} failed: {exc}"
                        )
                        continue
                    if analysis is None:
                        continue
                    analysis.image_id = (
                        f"img_p{analysis.page_number:03d}_r{global_idx:03d}"
                    )
                    # Preserve which source detected this region for later
                    # diagnosis / dashboard.
                    src = meta.get("_region_source")
                    rtype = meta.get("_region_type")
                    if src:
                        analysis.metadata.setdefault("region_source", src)
                    if rtype:
                        analysis.metadata.setdefault("region_type", rtype)
                    save_analysis_json(analysis, json_dir)
                    all_analyses.append(analysis)
                    global_idx += 1
            finally:
                # Crops are persistent on disk under _chart_regions/ — do
                # not delete them; they're cache + audit trail.
                pass

        # Single combined index file at the end so other stages can rely
        # on all_images.json having every entry from this run.
        json_dir, _ = ensure_dirs(output_dir)
        save_combined_json(all_analyses, json_dir)
        return all_analyses

    def _analyse_rendered_page(
        self,
        meta: dict,
        page_num: int,
        verbose: bool,
    ) -> ImageAnalysis | None:
        """Run the analysis pipeline on a full rendered page image."""
        from vision_engine.vision.prompts import get_page_render_prompt  # noqa: PLC0415

        path   = meta["path"]
        width  = meta["width"]
        height = meta["height"]

        analysis = ImageAnalysis.from_image_meta(meta, page_num, 0)
        analysis.visual_type = "infographic"  # full page is always a composite

        # OCR removed — vision LLM is the only summary source for rendered pages.
        analysis.ocr_text = ""

        if self.use_llm:
            system_p, user_p = get_page_render_prompt(analysis.ocr_text)
            raw = self.client.call_vision(path, system_p, user_p)
            if not raw:
                warnings.warn(
                    f"[VisionEngine] page {page_num}: vision model "
                    f"'{self.client.model}' returned empty response "
                    f"(timeout or all retries failed) — falling back to OCR."
                )
            else:
                parsed = parse_vision_response(raw)
                if parsed:
                    apply_to_analysis(analysis, parsed, self.client.model)
                    analysis.confidence = min(
                        analysis.confidence,
                        config.METHOD_CONFIDENCE["ollama_vision"],
                    )
                else:
                    warnings.warn(
                        f"[VisionEngine] page {page_num}: vision model "
                        f"returned content but JSON parsing failed "
                        f"(first 120 chars: {raw[:120]!r}) — falling back to OCR."
                    )

        merge_ocr_into_analysis(analysis)

        if not analysis.summary:
            analysis.summary = f"Rendered page {page_num}."
            analysis.analysis_method = "ocr_only"
            analysis.confidence = config.METHOD_CONFIDENCE["ocr_only"]

        extract_keywords(analysis)
        analysis.metadata["width"]  = width
        analysis.metadata["height"] = height
        analysis.metadata["render_mode"] = True
        return analysis

    # ── Source loaders ────────────────────────────────────────────────────────

    def _load_from_json(
        self,
        json_path: str,
        pages: list[int] | None,
    ) -> list[dict[str, Any]]:
        """Load image metadata from an all_pages.json file (pdf_parser output)."""
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)

        # all_pages.json structure: {"pages": [...]} or a direct list.
        pages_list: list[dict[str, Any]] = (
            data.get("pages", data) if isinstance(data, dict) else data
        )

        metas: list[dict[str, Any]] = []
        for page in pages_list:
            page_num = page.get("page_number", 0)
            if pages and page_num not in pages:
                continue
            for img in page.get("images", []):
                img_meta = dict(img)
                img_meta["_page"] = page_num
                metas.append(img_meta)
        return metas

    def _load_from_pdf(
        self,
        pdf_path: str,
        pages: list[int] | None,
        verbose: bool,
    ) -> list[dict[str, Any]]:
        """Extract images from a PDF on-the-fly and return metadata list."""
        try:
            import fitz  # noqa: PLC0415
        except ImportError:
            warnings.warn("[VisionEngine] PyMuPDF not installed — cannot extract from PDF.")
            return []

        try:
            # Use pdf_parser image extractor if available, else manual extraction.
            from pdf_parser.extractors.image_extractor import extract_images  # noqa: PLC0415
            from pdf_parser import config as pp_config  # noqa: PLC0415
            import pdfplumber  # noqa: PLC0415

            doc_fitz = fitz.open(pdf_path)
            plumber_doc = pdfplumber.open(pdf_path)
            total = len(doc_fitz)
            page_nums = pages if pages else list(range(1, total + 1))

            import tempfile, os  # noqa: PLC0415, E401
            tmp_img_dir = tempfile.mkdtemp(prefix="vision_imgs_")
            self._tmp_dirs.append(tmp_img_dir)
            metas: list[dict[str, Any]] = []

            for page_num in page_nums:
                if page_num < 1 or page_num > total:
                    continue
                fitz_page    = doc_fitz[page_num - 1]
                plumber_page = plumber_doc.pages[page_num - 1]
                images = extract_images(fitz_page, plumber_page, page_num, tmp_img_dir)
                for img in images:
                    d = img.to_dict()
                    d["_page"] = page_num
                    metas.append(d)
                if verbose and images:
                    print(f"  page {page_num:04d}: extracted {len(images)} image(s)")

            doc_fitz.close()
            plumber_doc.close()
            return metas

        except ImportError:
            # pdf_parser not available — do a minimal fitz-only extraction.
            return self._extract_images_fitz(pdf_path, pages, verbose)

    def _extract_images_fitz(
        self,
        pdf_path: str,
        pages: list[int] | None,
        verbose: bool,
    ) -> list[dict[str, Any]]:
        """Minimal image extraction using fitz only (no pdf_parser dependency)."""
        import fitz  # noqa: PLC0415
        import tempfile, os  # noqa: PLC0415, E401
        from PIL import Image  # noqa: PLC0415

        doc = fitz.open(pdf_path)
        total = len(doc)
        page_nums = pages if pages else list(range(1, total + 1))
        tmp_dir = tempfile.mkdtemp(prefix="vision_imgs_")
        self._tmp_dirs.append(tmp_dir)
        metas: list[dict[str, Any]] = []

        for page_num in page_nums:
            if page_num < 1 or page_num > total:
                continue
            page = doc[page_num - 1]
            for img_idx, img_info in enumerate(page.get_images(full=True)):
                try:
                    xref = img_info[0]
                    base = doc.extract_image(xref)
                    img_bytes = base["image"]
                    ext = base.get("ext", "png")

                    pil_img = Image.open(__import__("io").BytesIO(img_bytes))
                    w, h = pil_img.size
                    if w < config.MIN_ANALYSIS_DIM and h < config.MIN_ANALYSIS_DIM:
                        continue

                    fname = f"page_{page_num:03d}_img_{img_idx:02d}.png"
                    save_path = os.path.join(tmp_dir, fname)
                    pil_img.convert("RGB").save(save_path, "PNG")

                    bbox_rect = page.get_image_bbox(img_info)
                    metas.append({
                        "path":   save_path,
                        "bbox":   list(bbox_rect),
                        "width":  w,
                        "height": h,
                        "index":  img_idx,
                        "_page":  page_num,
                    })
                except Exception as exc:
                    warnings.warn(f"[VisionEngine] page {page_num} img {img_idx}: {exc}")

        doc.close()
        return metas
