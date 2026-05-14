"""
Image loading, resizing, and base64 encoding for the Vision Understanding Engine.

All functions operate on file paths (not fitz pages) because the images were
already extracted and saved to disk by the pdf_parser in Step 1.
"""

from __future__ import annotations

import base64
import io

from PIL import Image

from vision_engine import config


def load_image(path: str) -> Image.Image:
    """Open an image file and convert to RGB.

    Args:
        path: Absolute path to the image file (PNG, JPEG, etc.).

    Returns:
        RGB PIL Image.

    Raises:
        FileNotFoundError: If the file does not exist.
        OSError: If the file cannot be decoded as an image.
    """
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def resize_for_llm(
    img: Image.Image,
    max_dim: int = config.MAX_IMAGE_DIM,
) -> Image.Image:
    """Resize image so neither dimension exceeds max_dim, preserving aspect ratio.

    Models like LLaVA and moondream perform well at 512–1024px and process much
    faster than full-resolution inputs.

    Args:
        img:     Input PIL Image (already RGB).
        max_dim: Maximum pixel size for either width or height.

    Returns:
        Resized PIL Image (or original if already within bounds).
    """
    w, h = img.size
    if w <= max_dim and h <= max_dim:
        return img
    scale = max_dim / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    return img.resize((new_w, new_h), Image.LANCZOS)


def image_to_base64(img: Image.Image) -> str:
    """Encode a PIL Image to a base64 PNG string for the Ollama API.

    Args:
        img: RGB PIL Image.

    Returns:
        Base64-encoded string of the PNG bytes (no data-URI prefix).
    """
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def load_and_encode(
    path: str,
    max_dim: int = config.MAX_IMAGE_DIM,
) -> str:
    """Convenience: load → resize → base64-encode in one call.

    Args:
        path:    Absolute path to the image file.
        max_dim: Maximum dimension for resizing.

    Returns:
        Base64-encoded PNG string ready for the Ollama `images` field.
    """
    img = load_image(path)
    img = resize_for_llm(img, max_dim)
    return image_to_base64(img)


def compute_aspect_ratio(width: int, height: int) -> float:
    """Return width / height. Returns 1.0 for degenerate (zero) dimensions."""
    if height == 0:
        return 1.0
    return width / height


def is_too_small(width: int, height: int) -> bool:
    """Return True if the image is too small to analyse meaningfully.

    Both dimensions must exceed MIN_ANALYSIS_DIM to be worth sending to OCR/LLM.
    """
    return width < config.MIN_ANALYSIS_DIM and height < config.MIN_ANALYSIS_DIM


def get_image_dimensions(path: str) -> tuple[int, int]:
    """Return (width, height) without fully loading the image data.

    Uses PIL's lazy header-only read for efficiency.
    """
    with Image.open(path) as img:
        return img.size  # (width, height)
