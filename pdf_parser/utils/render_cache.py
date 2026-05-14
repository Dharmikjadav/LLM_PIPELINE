"""
Shared on-disk render cache for rasterised PDF pages.

Why
───
Today ``pdf_parser`` (for OCR), ``table_engine`` (for table-image fallback),
and ``vision_engine`` (for full-page chart analysis) each open the PDF
independently and call ``page.get_pixmap()``. On long financial reports this
is ~3 renders × ~200 pages × ~100 ms each = 60 s of redundant pixel ops
per indexing run.

This helper writes a single render per page to ``<cache_dir>/p_NNN_z{zoom}.png``
and signs the cache with the PDF's (size, mtime). Callers ask
``cached_render(pdf_path, page_num, zoom=1.5)`` and get back a path —
hit returns immediately, miss renders + writes.

Cache invalidation
──────────────────
A ``_cache_signature.json`` sidecar holds the PDF's size + mtime. If the
PDF on disk changes, the sidecar mismatches and the cache directory is
wiped on next access. This keeps the cache correct across edits without
the caller having to track invalidation manually.

Design notes
────────────
- One cache dir per source PDF — by default ``<output>/_render_cache/`` for
  the active run. Callers pass an explicit dir if they want sharing
  across runs / corpora.
- Lossless PNG by default — preserves chart line quality for downstream
  vision LLM. Pass ``fmt="jpeg"`` for ~5x smaller files when the consumer
  is OCR-only.
- Thread-safe at the directory level: ``os.replace`` is atomic on Windows
  and POSIX, so concurrent renders of the same page produce one final file.
"""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from typing import Literal

__all__ = ["cached_render", "render_cache_dir", "purge_cache"]


def render_cache_dir(output_dir: str) -> str:
    """Canonical cache location for an output dir. Always ``<output>/_render_cache``."""
    return os.path.join(output_dir, "_render_cache")


def _signature(pdf_path: str) -> dict:
    """Cheap fingerprint of the source PDF — used to detect edits."""
    try:
        st = os.stat(pdf_path)
        return {"size": st.st_size, "mtime": int(st.st_mtime)}
    except OSError:
        return {"size": 0, "mtime": 0}


def _ensure_dir(cache_dir: str, pdf_path: str) -> None:
    """Create ``cache_dir`` and validate / refresh its signature."""
    os.makedirs(cache_dir, exist_ok=True)
    sig_path = os.path.join(cache_dir, "_cache_signature.json")
    expected = _signature(pdf_path)
    try:
        if os.path.exists(sig_path):
            with open(sig_path, encoding="utf-8") as f:
                stored = json.load(f)
            if stored == expected:
                return
            # Signature mismatch — PDF changed since last run, drop stale renders.
            for name in os.listdir(cache_dir):
                if name.endswith(".png") or name.endswith(".jpg") \
                   or name.endswith(".jpeg"):
                    try:
                        os.remove(os.path.join(cache_dir, name))
                    except OSError:
                        pass
        with open(sig_path, "w", encoding="utf-8") as f:
            json.dump(expected, f)
    except Exception as exc:
        # A corrupt sidecar shouldn't break rendering — log and continue
        # without caching for this call. Next call refreshes.
        warnings.warn(f"[render_cache] cannot validate signature for {pdf_path}: {exc}")


def _format_path(cache_dir: str, page_num: int, zoom: float, fmt: str) -> str:
    """Canonical filename for a page render."""
    z = f"{zoom:.2f}".rstrip("0").rstrip(".")
    return os.path.join(cache_dir, f"p_{page_num:03d}_z{z}.{fmt}")


def cached_render(
    pdf_path: str,
    page_num: int,
    *,
    zoom: float = 1.5,
    cache_dir: str | None = None,
    output_dir: str = "output",
    fmt: Literal["png", "jpeg"] = "png",
    fitz_doc=None,
) -> str | None:
    """Return a path to a rendered page PNG, rendering on miss.

    Args:
        pdf_path:    Path to the source PDF.
        page_num:    1-based page number.
        zoom:        PyMuPDF zoom factor (1.5 = ~108 DPI, the vision_engine
                     default). Cache is keyed on zoom so multiple consumers
                     with different zooms coexist.
        cache_dir:   Explicit cache directory. None = derived from ``output_dir``.
        output_dir:  Used to derive ``cache_dir`` when not given.
        fmt:         ``png`` (lossless) or ``jpeg`` (smaller). PNG preserves
                     chart line quality and is the safe default.
        fitz_doc:    Optional open ``fitz.Document`` — passed to avoid the
                     cost of re-opening the PDF for every page when the
                     caller is iterating sequentially. When None, the
                     function opens its own short-lived handle.

    Returns:
        Absolute path to the cached PNG, or ``None`` on render failure.
    """
    cache_dir = cache_dir or render_cache_dir(output_dir)
    _ensure_dir(cache_dir, pdf_path)
    out_path = _format_path(cache_dir, page_num, zoom, fmt)

    # Cache hit — return immediately.
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return out_path

    try:
        import fitz  # noqa: PLC0415
    except ImportError:
        warnings.warn("[render_cache] PyMuPDF not installed — cannot render.")
        return None

    own_doc = False
    if fitz_doc is None:
        try:
            fitz_doc = fitz.open(pdf_path)
            own_doc = True
        except Exception as exc:
            warnings.warn(f"[render_cache] cannot open {pdf_path}: {exc}")
            return None

    try:
        if page_num < 1 or page_num > len(fitz_doc):
            return None
        page = fitz_doc[page_num - 1]
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)

        # Atomic write: render to a temp file, then os.replace into place.
        # Prevents concurrent workers from reading a half-written PNG.
        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix=f"render_p{page_num:03d}_", suffix=f".{fmt}",
            dir=cache_dir,
        )
        os.close(tmp_fd)
        try:
            pix.save(tmp_path)
            os.replace(tmp_path, out_path)
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

        return out_path
    except Exception as exc:
        warnings.warn(f"[render_cache] render page {page_num} failed: {exc}")
        return None
    finally:
        if own_doc:
            fitz_doc.close()


def purge_cache(cache_dir: str) -> int:
    """Remove every cached render. Returns the count of files deleted.

    Use after re-indexing or when troubleshooting stale renders.
    """
    if not os.path.isdir(cache_dir):
        return 0
    n = 0
    for name in os.listdir(cache_dir):
        if name == "_cache_signature.json" \
           or name.endswith(".png") or name.endswith(".jpg") \
           or name.endswith(".jpeg"):
            try:
                os.remove(os.path.join(cache_dir, name))
                n += 1
            except OSError:
                pass
    return n
