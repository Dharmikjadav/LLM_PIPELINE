"""
Fast page classifier — single fitz pass, no OCR, no LLM, no vision.

Why this exists
───────────────
Indexing a 290-page PDF used to take 3-4 hours because every page went
through every extractor (OCR, table, vision) regardless of whether the
page actually had any tables, images, or scanned content. The classifier
runs once at the start of the pipeline (<5 s for 300 pages on CPU) and
labels each page so the heavy extractors can skip pages they don't need.

Classifications
───────────────
  text     — plain-text page; no OCR, no vision, no table_engine
  scanned  — image-only or near-empty text; needs OCR
  table    — has a ruled grid AND substantial text; needs table_engine
  chart    — vector graphics with no embedded image; needs vision
  mixed    — text + embedded image (typical title page); needs vision

The heuristic is deliberately conservative — when in doubt, fall back to
"mixed" so a real chart is never silently dropped. Charts that the
classifier missed will still be picked up by
``vision_engine/utils/visual_density.py`` at the next stage.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import asdict, dataclass


# ── Heuristic thresholds ─────────────────────────────────────────────────────

MIN_CHARS_TEXT_PAGE      = 100   # below this → not a normal text page
SCANNED_CHAR_LIMIT       = 50    # below this + has image → scanned
CHART_DRAWINGS_THRESHOLD = 30    # vector chart heuristic
GRID_LINES_THRESHOLD     = 8     # min H + min V lines for a "ruled grid"
LINE_LEN_THRESHOLD       = 30.0  # PDF points; shorter segments are noise

# ── "mixed" → vision routing tightening ──────────────────────────────────────
# A page that has text PLUS an embedded image used to unconditionally route
# to the vision LLM ("mixed"). On annual reports with company logos in
# every header, decorative section-title icons, and page-number badges,
# that meant ~all pages went to vision — the single largest source of
# pipeline runtime. We now only set ``needs_vision=True`` for a "mixed"
# page when the embedded image is large enough to plausibly be the
# focal content (a chart, infographic, photo of the report's subject)
# rather than decoration.
MIXED_IMAGE_AREA_FRAC_THRESHOLD = 0.15  # image area / page area, 15 %
MIXED_DRAWINGS_FALLBACK         = 10    # OR ≥ this many vector drawings


@dataclass
class PageClassification:
    """One row of fast-pass classification output."""

    page_number: int
    type: str                       # text | scanned | table | chart | mixed
    text_chars: int
    image_count: int
    drawing_count: int
    has_grid: bool
    needs_ocr: bool
    needs_vision: bool
    needs_table_extraction: bool
    # Fraction of page area covered by embedded images, computed from
    # ``page.get_image_rects()``. Used to decide whether a "mixed" page
    # (text + embedded image) is worth sending to the vision LLM, or
    # whether the image is just a logo / page-number badge / decorative
    # icon. Defaults to 0.0 for back-compat with older saved JSON.
    image_area_frac: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "PageClassification":
        return PageClassification(
            page_number=int(d["page_number"]),
            type=str(d.get("type", "mixed")),
            text_chars=int(d.get("text_chars", 0)),
            image_count=int(d.get("image_count", 0)),
            drawing_count=int(d.get("drawing_count", 0)),
            has_grid=bool(d.get("has_grid", False)),
            needs_ocr=bool(d.get("needs_ocr", False)),
            needs_vision=bool(d.get("needs_vision", False)),
            needs_table_extraction=bool(d.get("needs_table_extraction", False)),
            image_area_frac=float(d.get("image_area_frac", 0.0)),
        )


# ── Grid heuristic ───────────────────────────────────────────────────────────

def _count_orthogonal_lines(drawings: list[dict]) -> tuple[int, int]:
    """Return (n_horizontal, n_vertical) line segments in the page drawings.

    Each PyMuPDF "drawing" is a path made of items; we look at line items
    where the start/end points share an x or y coordinate (within 0.5 pt).
    """
    h, v = 0, 0
    for path in drawings:
        for item in path.get("items", ()):
            # Items are tuples like ("l", p1, p2) for a line, or curves etc.
            if not item or len(item) < 3:
                continue
            kind = item[0]
            if kind != "l":   # only straight lines count
                continue
            try:
                p1, p2 = item[1], item[2]
                x1, y1 = p1.x, p1.y
                x2, y2 = p2.x, p2.y
            except AttributeError:
                continue
            dx, dy = abs(x2 - x1), abs(y2 - y1)
            if dy < 0.5 and dx >= LINE_LEN_THRESHOLD:
                h += 1
            elif dx < 0.5 and dy >= LINE_LEN_THRESHOLD:
                v += 1
    return h, v


# ── Per-page classification ─────────────────────────────────────────────────

def _image_area_fraction(page, n_images: int) -> float:
    """Return the fraction of page area covered by embedded raster images.

    Sums ``page.get_image_rects(xref)`` for every image on the page and
    divides by the page area. Overlapping image rects are over-counted —
    that's fine for the threshold check (we only need a rough "is the
    image actually large?" signal, and over-counting biases toward
    keeping the page in vision, which is the safe direction).

    Returns 0.0 on any error or when the page has no images.
    """
    if n_images <= 0:
        return 0.0
    try:
        page_rect = page.rect
        page_area = float(page_rect.width) * float(page_rect.height)
        if page_area <= 0:
            return 0.0
        total = 0.0
        for img in page.get_images(full=True):
            try:
                xref = img[0]
                for r in page.get_image_rects(xref):
                    total += float(r.width) * float(r.height)
            except Exception:
                continue
        return min(1.0, total / page_area)
    except Exception:
        return 0.0


def _classify_page(page, page_num: int) -> PageClassification:
    """Run the heuristic on a single fitz page."""
    try:
        text = page.get_text() or ""
    except Exception:
        text = ""
    try:
        n_images = len(page.get_images())
    except Exception:
        n_images = 0
    try:
        drawings = page.get_drawings()
    except Exception:
        drawings = []
    n_drawings = len(drawings)

    h_lines, v_lines = _count_orthogonal_lines(drawings)
    has_grid = h_lines >= GRID_LINES_THRESHOLD and v_lines >= GRID_LINES_THRESHOLD

    text_chars = len(text.strip())
    img_frac   = _image_area_fraction(page, n_images)

    # A "mixed" page only deserves vision if the embedded image actually
    # occupies a meaningful fraction of the page (≥ 15 %) OR the page is
    # also drawing-rich. Otherwise the image is almost certainly a header
    # logo / page-number badge / icon and vision adds nothing.
    mixed_image_is_focal = (
        img_frac >= MIXED_IMAGE_AREA_FRAC_THRESHOLD
        or n_drawings >= MIXED_DRAWINGS_FALLBACK
    )

    # Priority-ordered classification.
    # OCR was removed from the pipeline; ``needs_ocr`` is always False but
    # the field is kept on PageClassification for backwards-compatible JSON.
    if text_chars < SCANNED_CHAR_LIMIT and n_images >= 1:
        # Sparse page with images — vision can still summarise it visually.
        type_, ocr, vis, tbl = "scanned", False, True, False
    elif n_drawings >= CHART_DRAWINGS_THRESHOLD and n_images == 0 and not has_grid:
        type_, ocr, vis, tbl = "chart", False, True, False
    elif has_grid and text_chars > MIN_CHARS_TEXT_PAGE:
        type_, ocr, vis, tbl = "table", False, False, True
    elif n_images >= 1 and text_chars >= SCANNED_CHAR_LIMIT:
        # MIXED page: text + embedded image. Only set needs_vision when
        # the image is actually focal — otherwise it's decoration.
        type_, ocr, vis, tbl = "mixed", False, mixed_image_is_focal, False
    elif text_chars >= MIN_CHARS_TEXT_PAGE:
        type_, ocr, vis, tbl = "text", False, False, False
    else:
        # Sparse / weird page — be safe and try vision + tables.
        type_, ocr, vis, tbl = "mixed", False, True, True

    return PageClassification(
        page_number=page_num,
        type=type_,
        text_chars=text_chars,
        image_count=n_images,
        drawing_count=n_drawings,
        has_grid=has_grid,
        needs_ocr=ocr,
        needs_vision=vis,
        needs_table_extraction=tbl,
        image_area_frac=round(img_frac, 4),
    )


# ── Public API ───────────────────────────────────────────────────────────────

def classify_pdf_pages(pdf_path: str) -> list[PageClassification]:
    """Walk the PDF once with fitz and classify every page.

    Returns a list of ``PageClassification``, indexed by page (1-based).
    Empty list on open failure (the pipeline can still continue without it).
    """
    try:
        import fitz  # noqa: PLC0415
    except ImportError:
        warnings.warn("[page_classifier] PyMuPDF not installed — skipping classification.")
        return []

    try:
        doc = fitz.open(pdf_path)
    except Exception as exc:
        warnings.warn(f"[page_classifier] cannot open {pdf_path}: {exc}")
        return []

    out: list[PageClassification] = []
    try:
        for i, page in enumerate(doc):
            try:
                out.append(_classify_page(page, i + 1))
            except Exception as exc:
                warnings.warn(f"[page_classifier] page {i+1} classification failed: {exc}")
                # Conservative fallback: run vision + table extraction on
                # this page. OCR was removed so ``needs_ocr`` stays False.
                out.append(PageClassification(
                    page_number=i + 1, type="mixed",
                    text_chars=0, image_count=0, drawing_count=0, has_grid=False,
                    needs_ocr=False, needs_vision=True, needs_table_extraction=True,
                ))
    finally:
        doc.close()
    return out


def save_classification(pages_dir: str, classifications: list[PageClassification]) -> str:
    """Persist the classification list as ``<pages_dir>/json/_classification.json``."""
    out_dir = os.path.join(pages_dir, "json")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "_classification.json")
    payload = {
        "version": 1,
        "page_count": len(classifications),
        "pages": [c.to_dict() for c in classifications],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


def load_classification(pages_dir: str) -> dict[int, PageClassification] | None:
    """Read a previously saved classification, keyed by page number.

    Returns ``None`` if the file doesn't exist (caller should run the
    classifier first).
    """
    path = os.path.join(pages_dir, "json", "_classification.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return None
    out: dict[int, PageClassification] = {}
    for d in payload.get("pages", []):
        try:
            cls = PageClassification.from_dict(d)
            out[cls.page_number] = cls
        except Exception:
            continue
    return out or None


def summarize_classification(classifications: list[PageClassification]) -> dict[str, int]:
    """Count how many pages fell into each bucket (for verbose output)."""
    counts: dict[str, int] = {}
    for c in classifications:
        counts[c.type] = counts.get(c.type, 0) + 1
    return counts


def pages_needing(classifications: list[PageClassification], capability: str) -> list[int]:
    """Return the 1-based page numbers needing ``capability`` (ocr / vision / tables)."""
    if capability == "ocr":
        return [c.page_number for c in classifications if c.needs_ocr]
    if capability == "vision":
        return [c.page_number for c in classifications if c.needs_vision]
    if capability == "tables":
        return [c.page_number for c in classifications if c.needs_table_extraction]
    raise ValueError(f"unknown capability: {capability!r}")
