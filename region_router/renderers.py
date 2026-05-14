"""
Page renderers — abstract over PyMuPDF / pdfium so callers can pick.

Why two backends?
─────────────────
PyMuPDF (fitz) is the project default — fast, mature, used everywhere
else in the pipeline. pdfium (via ``pypdfium2``) is the reference
Chromium renderer with slightly different glyph dispatch / colour
handling on edge-case PDFs (e.g. some scanned-PDF variants and CJK
fonts where MuPDF rasterises differently from Chrome's PDF view).
The architecture spec lists both as USE — this module makes both
selectable without forcing a global switch.

Public API
──────────

    render_page(pdf_path, page_num, dpi=200, backend="pymupdf") -> PNG bytes
    render_page_to_path(pdf_path, page_num, out_path, dpi=200,
                        backend="pymupdf") -> out_path

``backend ∈ {"pymupdf", "pdfium", "auto"}``:
  - "pymupdf"  — PyMuPDF (always available; project default).
  - "pdfium"   — pypdfium2 (lazy import; install hint on miss).
  - "auto"     — try pdfium, fall back to pymupdf.

The renderer is intentionally narrow — no PDF parsing, no text
extraction. Everything else in the pipeline keeps using PyMuPDF for
page metadata, blocks, drawings, image rects. The renderer is just
for producing a raster the OCR / vision / TATR / DocLayout-YOLO
models will consume.
"""

from __future__ import annotations

import os
import tempfile
import warnings
from typing import Literal

Backend = Literal["pymupdf", "pdfium", "auto"]


def render_page(
    pdf_path: str, page_num: int, dpi: int = 200,
    backend: Backend = "pymupdf",
) -> bytes:
    """Render the 1-based ``page_num`` of ``pdf_path`` to PNG bytes."""
    chosen = _resolve_backend(backend)
    if chosen == "pdfium":
        return _render_pdfium(pdf_path, page_num, dpi)
    return _render_pymupdf(pdf_path, page_num, dpi)


def render_page_to_path(
    pdf_path: str, page_num: int, out_path: str | None = None,
    dpi: int = 200, backend: Backend = "pymupdf",
) -> str:
    """Render to a PNG file and return its path. Temp path if ``out_path`` is None."""
    if out_path is None:
        fd, out_path = tempfile.mkstemp(
            prefix=f"page_p{page_num:03d}_", suffix=".png",
        )
        os.close(fd)
    png = render_page(pdf_path, page_num, dpi=dpi, backend=backend)
    with open(out_path, "wb") as f:
        f.write(png)
    return out_path


# ── Backend implementations ──────────────────────────────────────────────────

def _render_pymupdf(pdf_path: str, page_num: int, dpi: int) -> bytes:
    import fitz  # noqa: PLC0415
    doc = fitz.open(pdf_path)
    try:
        if page_num - 1 >= len(doc):
            raise ValueError(f"page {page_num} out of range")
        page = doc[page_num - 1]
        zoom = dpi / 72.0
        pix  = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()


def _render_pdfium(pdf_path: str, page_num: int, dpi: int) -> bytes:
    try:
        import pypdfium2 as pdfium  # noqa: PLC0415
    except ImportError as exc:                                  # pragma: no cover
        raise ImportError(
            "pdfium backend requires pypdfium2.\n"
            "Install:  pip install pypdfium2\n"
            f"Original ImportError: {exc}"
        ) from exc
    # pypdfium2 1.x API. PdfDocument is a context manager-like object;
    # close() releases native handles.
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        if page_num - 1 >= len(pdf):
            raise ValueError(f"page {page_num} out of range")
        page  = pdf[page_num - 1]
        scale = dpi / 72.0
        pil   = page.render(scale=scale).to_pil()
        import io  # noqa: PLC0415
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return buf.getvalue()
    finally:
        try:
            pdf.close()
        except Exception:
            pass


# ── Backend selection ────────────────────────────────────────────────────────

def _resolve_backend(backend: Backend) -> str:
    if backend == "pymupdf":
        return "pymupdf"
    if backend == "pdfium":
        return "pdfium"
    # auto: try pdfium, fall back to pymupdf without warning.
    try:
        import pypdfium2  # noqa: F401, PLC0415
        return "pdfium"
    except ImportError:
        return "pymupdf"


def available_backends() -> list[str]:
    """Return the list of installed renderer backends — for diagnostics."""
    out: list[str] = []
    try:
        import fitz  # noqa: F401, PLC0415
        out.append("pymupdf")
    except ImportError:
        pass
    try:
        import pypdfium2  # noqa: F401, PLC0415
        out.append("pdfium")
    except ImportError:
        pass
    return out


__all__ = [
    "Backend",
    "render_page",
    "render_page_to_path",
    "available_backends",
]
