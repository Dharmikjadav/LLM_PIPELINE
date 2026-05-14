"""
Image extraction from a PyMuPDF page.

Each embedded image is decoded with Pillow, saved as PNG, and described by
an ImageData record.  Tiny artifacts (icons, bullets, watermarks) are skipped
via the IMAGE_MIN_DIMENSION_PX guard.  Very large raw images are skipped via
MAX_IMAGE_SIZE_MB to protect working memory.
"""

from __future__ import annotations

import io
import os
import warnings

import fitz  # PyMuPDF
from PIL import Image

from pdf_parser import config
from pdf_parser.extractors.image_filter import is_text_image
from pdf_parser.models.page_data import ImageData


def extract_images(
    page: fitz.Page,
    doc: fitz.Document,
    page_num: int,
    images_dir: str,
    filter_non_text: bool | None = None,
) -> list[ImageData]:
    """Extract and save all embedded images on *page*.

    Args:
        page:            Open fitz.Page object.
        doc:             The parent fitz.Document (needed for extract_image()).
        page_num:        1-based page number (used in output filenames).
        images_dir:      Directory where image files will be written.
        filter_non_text: When True, drop logos / photos / signatures / other
                         decorative images via :mod:`pdf_parser.extractors.
                         image_filter`. ``None`` means follow
                         :data:`config.FILTER_NON_TEXT_IMAGES`.

    Returns:
        List of ImageData instances (may be empty).
    """
    if filter_non_text is None:
        filter_non_text = config.FILTER_NON_TEXT_IMAGES
    results: list[ImageData] = []
    img_list = page.get_images(full=True)

    for img_index, img_info in enumerate(img_list):
        xref = img_info[0]

        try:
            base_image = doc.extract_image(xref)
        except Exception as exc:
            warnings.warn(f"Page {page_num}, image {img_index}: extract failed — {exc}")
            continue

        img_bytes = base_image.get("image", b"")
        if not img_bytes:
            continue

        # Guard: skip oversized raw images to protect memory.
        size_mb = len(img_bytes) / (1024 * 1024)
        if size_mb > config.MAX_IMAGE_SIZE_MB:
            warnings.warn(
                f"Page {page_num}, image {img_index}: skipped ({size_mb:.1f} MB > "
                f"{config.MAX_IMAGE_SIZE_MB} MB limit)"
            )
            continue

        try:
            pil_img = Image.open(io.BytesIO(img_bytes))
            width, height = pil_img.size
        except Exception as exc:
            warnings.warn(f"Page {page_num}, image {img_index}: PIL decode failed — {exc}")
            continue

        # Skip tiny artifacts.
        if width < config.IMAGE_MIN_DIMENSION_PX or height < config.IMAGE_MIN_DIMENSION_PX:
            continue

        # Determine bounding box on the page.
        bbox = _get_image_bbox(page, img_info)

        # Save as PNG.
        filename = f"page_{page_num:03d}_img_{img_index:02d}.png"
        save_path = os.path.join(images_dir, filename)
        try:
            if pil_img.mode not in ("RGB", "RGBA", "L"):
                pil_img = pil_img.convert("RGB")
            pil_img.save(save_path, format="PNG", optimize=True)
        except Exception as exc:
            warnings.warn(f"Page {page_num}, image {img_index}: save failed — {exc}")
            continue

        # Content-aware filter: drop decorative images so only "text-bearing"
        # ones (charts, tables-as-images, infographics, diagrams with labels,
        # screenshots) survive. Runs after save so the OCR call has a real
        # PNG path to read.
        if filter_non_text:
            keep, reason = is_text_image(save_path, width, height)
            if not keep:
                try:
                    os.remove(save_path)
                except OSError:
                    pass
                continue

        results.append(ImageData(
            path=os.path.abspath(save_path),
            bbox=bbox,
            width=width,
            height=height,
            index=img_index,
        ))

    return results


def _get_image_bbox(page: fitz.Page, img_info: tuple) -> list[float]:
    """Return [x0, y0, x1, y1] for an image on the page, or [0,0,0,0] on failure."""
    try:
        # img_info is the full tuple from get_images(full=True).
        rect = page.get_image_bbox(img_info)
        return [rect.x0, rect.y0, rect.x1, rect.y1]
    except Exception:
        return [0.0, 0.0, 0.0, 0.0]
