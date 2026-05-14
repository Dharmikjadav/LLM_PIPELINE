"""
Per-page region extractor for the vision engine.

Why
───
Today ``analyze_pdf_auto`` always rasterises the whole page and sends a
~1024×1500 px PNG to Ollama. On pages with multiple small charts (e.g.
sustainability KPI grids, multi-quadrant performance breakdowns) this means
the model spends most of its inference budget on whitespace between charts
and on text it can't act on.

This module detects visually-distinct regions on a page from three sources,
in priority order:

1. **pdf_parser embedded-image bboxes** — cheapest. pdf_parser already
   wrote per-image bboxes into ``page_NNN.json["images"]``. We just read
   them.
2. **PyMuPDF vector-drawing clusters** — free. ``page.get_drawings()``
   yields vector primitives with bboxes; spatially-close primitives are
   one chart.
3. **PP-Structure layout** — richer, optional. ``paddleocr.PPStructure``
   identifies ``figure`` regions with reading order. Lazy-import behind
   try/except so a missing install just degrades to the cheaper sources.

The function returns a small dataclass list with per-region PNG paths
(under ``<output>/_chart_regions/``) and a coverage ratio (region area
÷ page area). Callers can use coverage_ratio to decide whether to crop
into regions or keep the full page render: a single region covering
>70 % of the page is a dashboard, not a multi-chart page, and the
full-page render path is the better fit there.

The crops are cached by content signature so repeat extractions are free.
"""

from __future__ import annotations

import glob
import json
import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

RegionSource = Literal["embedded", "drawings", "pp_structure", "full_page"]


@dataclass
class RegionCrop:
    """One detected region on a page, with its cached PNG ready for vision."""

    page_number: int
    bbox: list[float]                       # [x0, y0, x1, y1] in PDF points
    region_type: str                        # "figure" | "chart" | "embedded_image"
    source: RegionSource                    # which detector found this region
    png_path: str                           # crop file on disk
    coverage_ratio: float = 0.0             # area / page area, 0–1
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_meta(self) -> dict[str, Any]:
        """Convert to the dict shape ``VisionEngine._analyse_image`` consumes."""
        x0, y0, x1, y1 = self.bbox
        return {
            "path":   self.png_path,
            "bbox":   self.bbox,
            "width":  max(0, int(x1 - x0)),
            "height": max(0, int(y1 - y0)),
            "index":  0,
            "_page":  self.page_number,
            "_region_source": self.source,
            "_region_type":   self.region_type,
            "_coverage":      self.coverage_ratio,
        }


def chart_regions_dir(output_dir: str) -> str:
    """Canonical cache location for per-region crops."""
    return os.path.join(output_dir, "_chart_regions")


# ── Source 1: pdf_parser embedded-image bboxes ────────────────────────────────

def _load_pages_dir_embedded_images(
    pages_dir: str, page_num: int,
) -> list[dict[str, Any]]:
    """Read embedded image entries for ``page_num`` from pdf_parser output.

    Tries the per-page file first, then the combined ``all_pages.json``.
    """
    direct = os.path.join(pages_dir, "json", f"page_{page_num:03d}.json")
    if os.path.exists(direct):
        try:
            with open(direct, encoding="utf-8") as f:
                d = json.load(f)
            return list(d.get("images", []))
        except Exception as exc:
            warnings.warn(f"[region_extractor] cannot read {direct}: {exc}")

    combined = os.path.join(pages_dir, "json", "all_pages.json")
    if os.path.exists(combined):
        try:
            with open(combined, encoding="utf-8") as f:
                d = json.load(f)
            pages = d.get("pages", d) if isinstance(d, dict) else d
            for p in pages:
                if p.get("page_number") == page_num:
                    return list(p.get("images", []))
        except Exception as exc:
            warnings.warn(f"[region_extractor] cannot read {combined}: {exc}")
    return []


# ── Source 2: PyMuPDF drawing clusters ────────────────────────────────────────

def _drawings_clusters(
    fitz_page, min_cluster_size: int = 5, gap_tol: float = 12.0,
) -> list[list[float]]:
    """Cluster vector primitives by spatial proximity. Returns bbox list."""
    try:
        drawings = fitz_page.get_drawings()
    except Exception:
        return []

    rects: list[list[float]] = []
    for d in drawings:
        # Each entry has a 'rect' (fitz.Rect) covering its primitives.
        r = d.get("rect")
        if r is None:
            continue
        x0, y0, x1, y1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
        if x1 <= x0 or y1 <= y0:
            continue
        rects.append([x0, y0, x1, y1])

    if not rects:
        return []

    # Simple union-find by bbox proximity. Two rects are in the same cluster
    # if their expanded bboxes (by gap_tol on each side) overlap.
    n = len(rects)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    def expanded(r: list[float]) -> list[float]:
        return [r[0] - gap_tol, r[1] - gap_tol, r[2] + gap_tol, r[3] + gap_tol]

    def overlaps(a: list[float], b: list[float]) -> bool:
        return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])

    expanded_rects = [expanded(r) for r in rects]
    for i in range(n):
        for j in range(i + 1, n):
            if overlaps(expanded_rects[i], expanded_rects[j]):
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    bboxes: list[list[float]] = []
    for members in groups.values():
        if len(members) < min_cluster_size:
            continue
        xs0 = [rects[m][0] for m in members]
        ys0 = [rects[m][1] for m in members]
        xs1 = [rects[m][2] for m in members]
        ys1 = [rects[m][3] for m in members]
        bboxes.append([min(xs0), min(ys0), max(xs1), max(ys1)])
    return bboxes


# ── Source 3: PP-Structure layout (optional) ──────────────────────────────────

_PP_STRUCTURE: Any = None
_PP_TRIED = False


def _pp_structure() -> Any:
    """Lazy-load PaddleOCR's PPStructure. ``None`` when the import path fails.

    PaddleOCR has shifted module paths between 2.x and 3.x; we probe both.
    """
    global _PP_STRUCTURE, _PP_TRIED
    if _PP_TRIED:
        return _PP_STRUCTURE
    _PP_TRIED = True
    try:
        from paddleocr import PPStructure  # noqa: PLC0415  # 2.x path
    except ImportError:
        try:
            from paddleocr.ppstructure import PPStructure  # noqa: PLC0415  # 3.x path
        except ImportError:
            _PP_STRUCTURE = None
            return None
    try:
        _PP_STRUCTURE = PPStructure(
            table=False, ocr=False, show_log=False,
        )
    except Exception as exc:
        warnings.warn(f"[region_extractor] PPStructure init failed: {exc}")
        _PP_STRUCTURE = None
    return _PP_STRUCTURE


def _pp_structure_regions(image_path: str) -> list[dict[str, Any]]:
    """Return PP-Structure figure regions for one page image, or [] on miss."""
    pp = _pp_structure()
    if pp is None:
        return []
    try:
        result = pp(image_path)
    except Exception as exc:
        warnings.warn(f"[region_extractor] PP-Structure inference failed: {exc}")
        return []
    figs: list[dict[str, Any]] = []
    for r in result or []:
        rtype = (r.get("type") or "").lower()
        if rtype not in ("figure", "image", "chart"):
            continue
        bbox = r.get("bbox")
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            continue
        figs.append({
            "bbox":   [float(b) for b in bbox],
            "type":   rtype,
            "source": "pp_structure",
        })
    return figs


# ── Public API ────────────────────────────────────────────────────────────────

def extract_chart_regions(
    pdf_path: str,
    page_num: int,
    *,
    pages_dir: str | None = None,
    output_dir: str = "vision_engine/output",
    zoom: float = 1.5,
    fitz_doc: Any = None,
    use_pp_structure: bool = False,
) -> list[RegionCrop]:
    """Detect and crop chart / figure regions on a single page.

    Args:
        pdf_path:        Path to the source PDF.
        page_num:        1-based page number.
        pages_dir:       Optional pdf_parser output dir; when given,
                         already-extracted embedded images are used directly
                         (no re-render needed for that source).
        output_dir:      Where to write crops under ``_chart_regions/``.
        zoom:            Matrix zoom for the source render (must match the
                         render_cache zoom so crops align with the cached
                         page render).
        fitz_doc:        Optional open ``fitz.Document``. When None the
                         function opens its own short-lived handle.
        use_pp_structure: When True, also call PPStructure as a recall
                         booster. Off by default — adds ~500 ms-1 s/page.

    Returns:
        List of ``RegionCrop`` objects. Empty when no regions found.
        Callers check ``coverage_ratio`` on the first crop: if a single
        region covers >70 % of the page, the page is best treated as one
        dashboard, not a multi-chart page.
    """
    crops_dir = chart_regions_dir(output_dir)
    os.makedirs(crops_dir, exist_ok=True)

    try:
        import fitz  # noqa: PLC0415
    except ImportError:
        warnings.warn("[region_extractor] PyMuPDF not installed — empty result.")
        return []

    own_doc = False
    if fitz_doc is None:
        try:
            fitz_doc = fitz.open(pdf_path)
            own_doc = True
        except Exception as exc:
            warnings.warn(f"[region_extractor] cannot open {pdf_path}: {exc}")
            return []

    try:
        if page_num < 1 or page_num > len(fitz_doc):
            return []
        page = fitz_doc[page_num - 1]
        page_rect = page.rect
        page_w, page_h = float(page_rect.width), float(page_rect.height)
        page_area = max(1.0, page_w * page_h)

        candidates: list[tuple[list[float], str, RegionSource]] = []

        # Source 1: pdf_parser embedded images (cheapest)
        if pages_dir:
            for img in _load_pages_dir_embedded_images(pages_dir, page_num):
                bbox = img.get("bbox")
                if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
                    continue
                # Clip to page rect; some PDFs report negative coordinates.
                x0 = max(0.0, float(bbox[0]))
                y0 = max(0.0, float(bbox[1]))
                x1 = min(page_w, float(bbox[2]))
                y1 = min(page_h, float(bbox[3]))
                if x1 <= x0 or y1 <= y0:
                    continue
                candidates.append(([x0, y0, x1, y1], "embedded_image", "embedded"))

        # Source 2: vector drawing clusters (free)
        for bbox in _drawings_clusters(page):
            x0 = max(0.0, bbox[0])
            y0 = max(0.0, bbox[1])
            x1 = min(page_w, bbox[2])
            y1 = min(page_h, bbox[3])
            if x1 <= x0 or y1 <= y0:
                continue
            candidates.append(([x0, y0, x1, y1], "chart", "drawings"))

        # Source 3: PP-Structure (optional, costlier)
        if use_pp_structure:
            # PP-Structure needs a rendered page to work on. Reuse the
            # render cache so we don't pay twice.
            try:
                from pdf_parser.utils.render_cache import cached_render  # noqa: PLC0415
                render_path = cached_render(
                    pdf_path, page_num, zoom=zoom, output_dir=output_dir,
                )
            except Exception:
                render_path = None
            if render_path:
                for r in _pp_structure_regions(render_path):
                    # PP-Structure bboxes are in render-image pixel coords.
                    # Convert to PDF points (page coords ÷ zoom).
                    rb = r["bbox"]
                    bbox_pdf = [
                        max(0.0, rb[0] / zoom),
                        max(0.0, rb[1] / zoom),
                        min(page_w, rb[2] / zoom),
                        min(page_h, rb[3] / zoom),
                    ]
                    if bbox_pdf[2] > bbox_pdf[0] and bbox_pdf[3] > bbox_pdf[1]:
                        candidates.append(
                            (bbox_pdf, r["type"], "pp_structure")
                        )

        if not candidates:
            return []

        # Deduplicate by bbox overlap — sources often agree.
        deduped: list[tuple[list[float], str, RegionSource]] = []
        for bbox, rtype, src in candidates:
            keep = True
            for kept_bbox, _, _ in deduped:
                if _iou(bbox, kept_bbox) > 0.6:
                    keep = False
                    break
            if keep:
                deduped.append((bbox, rtype, src))

        crops: list[RegionCrop] = []
        for idx, (bbox, rtype, src) in enumerate(deduped):
            x0, y0, x1, y1 = bbox
            area = max(1.0, (x1 - x0) * (y1 - y0))
            coverage = min(1.0, area / page_area)

            # Render the crop. Pad slightly so axis labels / surrounding
            # chart annotations aren't cut off — 4 pt at zoom=1.5 → ~6 px.
            pad = 4.0
            clip = fitz.Rect(
                max(0.0, x0 - pad), max(0.0, y0 - pad),
                min(page_w, x1 + pad), min(page_h, y1 + pad),
            )
            try:
                pix = page.get_pixmap(
                    clip=clip, matrix=fitz.Matrix(zoom, zoom), alpha=False,
                )
                # Filename includes the source so the cache stays distinct
                # across detector runs.
                out_path = os.path.join(
                    crops_dir,
                    f"p_{page_num:03d}_r{idx:02d}_{src}.png",
                )
                if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
                    pix.save(out_path)
            except Exception as exc:
                warnings.warn(
                    f"[region_extractor] crop failed p.{page_num} r{idx}: {exc}"
                )
                continue

            crops.append(RegionCrop(
                page_number=page_num,
                bbox=[x0, y0, x1, y1],
                region_type=rtype,
                source=src,
                png_path=out_path,
                coverage_ratio=coverage,
            ))

        # Sort by area descending — biggest region first. Lets the caller's
        # >70 %-coverage decision short-circuit on crops[0].
        crops.sort(key=lambda c: -c.coverage_ratio)
        return crops
    finally:
        if own_doc:
            fitz_doc.close()


def _iou(a: list[float], b: list[float]) -> float:
    """Intersection-over-union of two bboxes."""
    ix0 = max(a[0], b[0]); iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2]); iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    union = (
        (a[2] - a[0]) * (a[3] - a[1])
        + (b[2] - b[0]) * (b[3] - b[1])
        - inter
    )
    return inter / union if union > 0 else 0.0


def best_strategy(crops: list[RegionCrop], dashboard_threshold: float = 0.7) -> str:
    """Pick ``"regions"`` or ``"full_page"`` for the caller.

    - No crops → ``"full_page"`` (nothing to crop, fall back to legacy path).
    - One crop covers > ``dashboard_threshold`` → ``"full_page"`` (it's a
      dashboard whose categories are best understood holistically).
    - Multiple crops, all small → ``"regions"`` (multi-chart page; crops
      give sharper signal per call).
    """
    if not crops:
        return "full_page"
    if crops[0].coverage_ratio >= dashboard_threshold:
        return "full_page"
    return "regions"


def purge_region_cache(output_dir: str) -> int:
    """Delete every cached crop. Returns count removed."""
    d = chart_regions_dir(output_dir)
    if not os.path.isdir(d):
        return 0
    n = 0
    for name in os.listdir(d):
        if name.endswith(".png"):
            try:
                os.remove(os.path.join(d, name))
                n += 1
            except OSError:
                pass
    return n


__all__ = [
    "RegionCrop", "RegionSource",
    "chart_regions_dir", "extract_chart_regions",
    "best_strategy", "purge_region_cache",
]
