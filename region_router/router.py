"""
RegionRouter — orchestrate layout detection + region routing for a PDF.

Per-page pipeline
─────────────────
1. ``LayoutDetector.detect()`` returns regions with bbox + type.
2. The router assigns reading order: column clustering on the surviving
   region bboxes, then top-to-bottom within each column.
3. For each region, dispatch to the matching ``RegionProvider`` to fill
   ``region.content``. Provider failures escalate to the registered
   ``RegionType.COMPLEX`` provider (MinerU when available) and finally
   to ``extraction_status = "failed"``.
4. Persist a per-page JSON at ``<output_dir>/regions/page_NNN.json``.
5. Write a corpus index at ``<output_dir>/regions/_regions_index.json``
   that downstream PageIndex / merge stages can consume without
   importing this module.

Concurrency
───────────
``process_pdf`` fans pages out across ``config.ROUTER_PAGE_WORKERS``
workers. Provider work that itself uses Ollama (ChartProvider) or
PaddleOCR (OCRTextProvider) is GPU-serialized at the model layer; the
worker count is conservative on purpose so we don't backpressure the
GPU queue.
"""

from __future__ import annotations

import json
import os
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from region_router import config
from region_router.detectors import HeuristicLayoutDetector, LayoutDetector
from region_router.models import (
    PageRegions,
    Region,
    RegionType,
)
from region_router.providers import (
    BorderedTableProvider,
    BorderlessTableProvider,
    ChartProvider,
    OCRTextProvider,
    RegionProvider,
    TextProvider,
)


class RegionRouter:
    """Route per-page regions through detection + provider chains."""

    def __init__(
        self,
        detector: LayoutDetector,
        providers: dict[RegionType, RegionProvider],
        output_dir: str,
        complex_provider: RegionProvider | None = None,
        verbose: bool = False,
    ) -> None:
        """
        Args:
            detector:          The active layout detector (one per router).
            providers:         RegionType → RegionProvider map. Region types
                               without a provider are marked "skipped".
            output_dir:        Run-scoped output directory; regions land in
                               ``<output_dir>/regions/``.
            complex_provider:  Optional fallback for regions that hit
                               COMPLEX or whose primary provider fails.
                               Typically MinerU; can be None.
            verbose:           Per-page progress to stdout.
        """
        self.detector          = detector
        self.providers         = providers
        self.output_dir        = output_dir
        self.complex_provider  = complex_provider
        self.verbose           = verbose
        self._regions_dir      = os.path.join(output_dir,
                                                config.REGION_OUTPUT_DIR_NAME)
        os.makedirs(self._regions_dir, exist_ok=True)

    # ── Single-page processing ────────────────────────────────────────────────

    def process_page(self, pdf_path: str, page_num: int) -> PageRegions:
        t0 = time.perf_counter()
        page_size = _page_size(pdf_path, page_num)

        try:
            regions = self.detector.detect(pdf_path, page_num)
        except Exception as exc:
            warnings.warn(
                f"[region_router] detector {self.detector.name} failed on page "
                f"{page_num}: {exc}",
                stacklevel=2,
            )
            regions = []

        regions, column_count = _assign_reading_order(regions, page_size)

        fallback_used = False
        for region in regions:
            self._dispatch(region, pdf_path)
            if region.region_type == RegionType.COMPLEX:
                fallback_used = True

        page_regions = PageRegions(
            page_number     = page_num,
            page_size       = page_size,
            layout_detector = self.detector.name,
            column_count    = column_count,
            regions         = regions,
            elapsed_sec     = time.perf_counter() - t0,
            fallback_used   = fallback_used,
        )
        self._write_page_json(page_regions)
        if self.verbose:
            n_ok = sum(1 for r in regions if r.extraction_status == "extracted")
            print(
                f"  region_router p.{page_num:03d}: {len(regions)} regions "
                f"({n_ok} extracted, cols={column_count}) "
                f"[{page_regions.elapsed_sec:.2f}s]"
            )
        return page_regions

    # ── Multi-page processing ────────────────────────────────────────────────

    def process_pdf(
        self, pdf_path: str, pages: list[int] | None = None,
    ) -> list[PageRegions]:
        """Process pages in parallel and write the corpus index."""
        if pages is None:
            try:
                import fitz  # noqa: PLC0415
                doc = fitz.open(pdf_path)
                pages = list(range(1, len(doc) + 1))
                doc.close()
            except Exception as exc:
                warnings.warn(f"[region_router] cannot enumerate pages: {exc}")
                return []

        results: list[PageRegions] = [None] * len(pages)  # type: ignore[list-item]
        order = {p: i for i, p in enumerate(pages)}
        workers = max(1, config.ROUTER_PAGE_WORKERS)

        if self.verbose:
            print(f"[region_router] {len(pages)} page(s) → "
                  f"{workers} worker(s); detector={self.detector.name}")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(self._safe_process_page, pdf_path, p): p
                for p in pages
            }
            for fut in as_completed(futures):
                p = futures[fut]
                try:
                    results[order[p]] = fut.result()
                except Exception as exc:
                    warnings.warn(
                        f"[region_router] page {p} crashed: {exc}\n"
                        f"{traceback.format_exc()}"
                    )
                    results[order[p]] = PageRegions(
                        page_number=p, page_size=[0.0, 0.0],
                        layout_detector=self.detector.name,
                    )

        self._write_corpus_index(results, pdf_path)
        return results

    # ── Provider dispatch ────────────────────────────────────────────────────

    def _dispatch(self, region: Region, pdf_path: str) -> None:
        primary = self.providers.get(region.region_type)
        if primary is None:
            region.extraction_status = "skipped"
            region.extras.setdefault(
                "skip_reason",
                f"no provider for region_type={region.region_type.value}",
            )
            return
        self._run_provider(primary, region, pdf_path)
        # Escalate to MinerU on confidence-fallback or hard failure.
        if (region.extraction_status == "failed"
                and self.complex_provider is not None):
            old_type = region.region_type
            region.region_type = RegionType.COMPLEX
            region.extras["escalated_from"] = old_type.value
            self._run_provider(self.complex_provider, region, pdf_path)

    def _run_provider(
        self, provider: RegionProvider, region: Region, pdf_path: str,
    ) -> None:
        try:
            provider.fill(region, pdf_path)
        except Exception as exc:
            region.extraction_status = "failed"
            region.extras.setdefault("error", f"{provider.name}: {exc}")
            warnings.warn(
                f"[region_router] provider {provider.name} on "
                f"{region.region_id}: {exc}",
                stacklevel=2,
            )

    # ── Persistence ──────────────────────────────────────────────────────────

    def _write_page_json(self, pr: PageRegions) -> None:
        path = os.path.join(
            self._regions_dir,
            config.REGION_PAGE_FILE_FMT.format(page=pr.page_number),
        )
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(pr.to_dict(), f, ensure_ascii=False, indent=2)
        except Exception as exc:
            warnings.warn(f"[region_router] write {path} failed: {exc}")

    def _write_corpus_index(
        self, results: list[PageRegions], pdf_path: str,
    ) -> None:
        index = {
            "pdf_path":         pdf_path,
            "layout_detector":  self.detector.name,
            "provider_map": {
                rt.value: prov.name for rt, prov in self.providers.items()
            },
            "complex_provider":
                self.complex_provider.name if self.complex_provider else None,
            "total_pages":      len(results),
            "page_summary": [
                {
                    "page":           pr.page_number,
                    "region_count":   len(pr.regions),
                    "fallback_used":  pr.fallback_used,
                    "elapsed_sec":    round(pr.elapsed_sec, 4),
                    "region_types":   _type_counts(pr.regions),
                }
                for pr in results if pr is not None
            ],
        }
        path = os.path.join(self._regions_dir, config.REGION_INDEX_FILE)
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(index, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            warnings.warn(f"[region_router] write index failed: {exc}")

    def _safe_process_page(self, pdf_path: str, page_num: int) -> PageRegions:
        try:
            return self.process_page(pdf_path, page_num)
        except Exception as exc:
            warnings.warn(
                f"[region_router] page {page_num} threw out of process_page: "
                f"{exc}"
            )
            return PageRegions(
                page_number=page_num, page_size=[0.0, 0.0],
                layout_detector=self.detector.name,
            )


# ── Reading-order assignment ─────────────────────────────────────────────────

def _assign_reading_order(
    regions: list[Region], page_size: list[float],
) -> tuple[list[Region], int]:
    """Assign ``reading_order`` and ``column`` to every region.

    Strategy (matches what pdf_parser/extractors/reading_order.py does for
    text blocks, generalized to all region types):
      1. Strip HEADER/FOOTER from the ordering pass (they keep order=-1
         so downstream consumers can choose to ignore them).
      2. Cluster the remaining regions into columns by x-centroid gap.
         A gap > COLUMN_GAP_FRAC × page_width splits columns.
      3. Within each column, sort top-to-bottom by bbox.y0.
      4. Concatenate columns left-to-right.
    Returns the regions list (mutated) and the inferred column_count.
    """
    if not regions or page_size[0] <= 0:
        return regions, 1

    body = [r for r in regions if r.region_type
            not in (RegionType.HEADER, RegionType.FOOTER)]
    if not body:
        return regions, 1

    page_w = page_size[0]
    centres = sorted(
        ((r.bbox[0] + r.bbox[2]) / 2.0, r)
        for r in body
    )
    # Build columns from x-centroid gaps.
    gap_thresh = page_w * config.COLUMN_GAP_FRAC
    columns: list[list[Region]] = [[]]
    last_x: float | None = None
    for cx, r in centres:
        if last_x is not None and (cx - last_x) > gap_thresh:
            columns.append([])
        columns[-1].append(r)
        last_x = cx

    # Tag and sort.
    counter = 0
    for col_idx, col in enumerate(columns):
        col.sort(key=lambda r: r.bbox[1])
        for r in col:
            r.column        = col_idx
            r.reading_order = counter
            counter += 1
    return regions, len(columns)


# ── Tiny helpers ─────────────────────────────────────────────────────────────

def _page_size(pdf_path: str, page_num: int) -> list[float]:
    try:
        import fitz  # noqa: PLC0415
        doc = fitz.open(pdf_path)
        try:
            if page_num - 1 >= len(doc):
                return [0.0, 0.0]
            r = doc[page_num - 1].rect
            return [float(r.width), float(r.height)]
        finally:
            doc.close()
    except Exception:
        return [0.0, 0.0]


def _type_counts(regions: list[Region]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in regions:
        out[r.region_type.value] = out.get(r.region_type.value, 0) + 1
    return out


# ── Default factory ──────────────────────────────────────────────────────────

def build_default_router(
    output_dir: str,
    pages_dir:  str | None = None,
    tables_dir: str | None = None,
    vision_dir: str | None = None,
    enable_ocr_text: bool = True,
    complex_provider: RegionProvider | None = None,
    verbose: bool = False,
    use_liteparse: bool = False,
    liteparse_output_dir: str | None = None,
) -> RegionRouter:
    """Wire up the default detector + providers.

    When ``use_liteparse=True`` AND the ``lit`` binary is installed,
    the router uses ``LiteParseLayoutDetector`` as the primary detector
    and ``LiteParseTextProvider`` / ``LiteParseTableProvider`` for TEXT
    / TABLE region types. The legacy ``HeuristicLayoutDetector`` is the
    fallback when LiteParse construction fails (binary missing,
    runtime error).

    Args:
        use_liteparse:        Enable LiteParse layout + text + table
                              providers when the binary is available.
        liteparse_output_dir: Override the LiteParse cache root. Defaults
                              to ``<output_dir>/liteparse_engine``.
    """
    detector: "LayoutDetector"
    use_liteparse_resolved = False
    if use_liteparse:
        # Try LiteParse first. Falls through to heuristic on ImportError.
        try:
            from region_router.detectors import (        # noqa: PLC0415
                LiteParseLayoutDetector,
            )
            lp_out = liteparse_output_dir or (
                f"{output_dir}/liteparse_engine"
            )
            detector = LiteParseLayoutDetector(
                output_dir=lp_out, verbose=verbose,
            )
            use_liteparse_resolved = True
            if verbose:
                print("[region_router] LiteParse detector active")
        except ImportError as exc:
            if verbose:
                print(f"[region_router] LiteParse unavailable, "
                      f"falling back to heuristic: {exc}")
            detector = HeuristicLayoutDetector(
                pages_dir=pages_dir, tables_dir=tables_dir,
                vision_dir=vision_dir,
            )
    else:
        detector = HeuristicLayoutDetector(
            pages_dir=pages_dir, tables_dir=tables_dir,
            vision_dir=vision_dir,
        )

    text_provider: RegionProvider = TextProvider()
    if enable_ocr_text:
        # OCR provider sits in extras for the router to escalate to when
        # native text returns empty. We keep it as the COMPLEX fallback
        # too, separate from MinerU. Simpler initial wiring: register
        # ``TextProvider`` and let ``OCRTextProvider`` be a manual escalation
        # by the caller. (Future improvement: chain providers per type.)
        pass

    if use_liteparse_resolved:
        from region_router.providers import (            # noqa: PLC0415
            LiteParseTableProvider,
            LiteParseTextProvider,
        )
        # LiteParse-emitted regions carry their content in ``extras``;
        # the providers below read it directly with no extra subprocess
        # work. Text-like region types share one provider instance.
        lp_text  = LiteParseTextProvider()
        lp_table = LiteParseTableProvider()
        providers: dict[RegionType, RegionProvider] = {
            RegionType.TEXT:             lp_text,
            RegionType.HEADER:           lp_text,
            RegionType.FOOTER:           lp_text,
            RegionType.TABLE_BORDERED:   lp_table,
            RegionType.TABLE_BORDERLESS: lp_table,
            RegionType.CHART:            ChartProvider(vision_dir),
            RegionType.DIAGRAM:          ChartProvider(vision_dir),
            RegionType.FIGURE:           ChartProvider(vision_dir),
        }
    else:
        providers = {
            RegionType.TEXT:             text_provider,
            RegionType.HEADER:           text_provider,
            RegionType.FOOTER:           text_provider,
            RegionType.TABLE_BORDERED:   BorderedTableProvider(tables_dir),
            RegionType.TABLE_BORDERLESS: BorderlessTableProvider(tables_dir),
            RegionType.CHART:            ChartProvider(vision_dir),
            RegionType.DIAGRAM:          ChartProvider(vision_dir),
            RegionType.FIGURE:           ChartProvider(vision_dir),
        }

    return RegionRouter(
        detector=detector,
        providers=providers,
        output_dir=output_dir,
        complex_provider=complex_provider,
        verbose=verbose,
    )


__all__ = ["RegionRouter", "build_default_router"]
