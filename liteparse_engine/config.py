"""
Tunables for the LiteParse subprocess wrapper.

LiteParse is a Node.js OSS PDF parser (github.com/run-llama/liteparse).
We invoke its `lit` binary as a subprocess and consume its JSON output.

Everything is overridable via environment variable so an operator can
swap the binary path / timeout / DPI without code changes.
"""

from __future__ import annotations

import os
import shutil

# ── Binary discovery ─────────────────────────────────────────────────────────
# Order: explicit env var > on PATH > vendored fallback (not present here).
# `lit` is the CLI installed by `npm install -g liteparse`.
LITEPARSE_BIN = os.environ.get("LITEPARSE_BIN", "").strip() or "lit"

# ── Timeouts ─────────────────────────────────────────────────────────────────
# Per-page budget. The wrapper computes total = max(LITEPARSE_TIMEOUT_MIN,
# n_pages * LITEPARSE_TIMEOUT_PER_PAGE). 8 s/page is comfortable for
# native-text PDFs; raise for OCR-heavy scans.
LITEPARSE_TIMEOUT_PER_PAGE = float(
    os.environ.get("LITEPARSE_TIMEOUT_PER_PAGE", "8.0")
)
LITEPARSE_TIMEOUT_MIN      = float(
    os.environ.get("LITEPARSE_TIMEOUT_MIN", "30.0")
)

# ── Rendering ────────────────────────────────────────────────────────────────
# DPI passed to LiteParse for screenshot / OCR fallback. 200 is LiteParse's
# documented sweet-spot; raise on very small fonts.
LITEPARSE_DPI = int(os.environ.get("LITEPARSE_DPI", "200"))

# ── Output paths ─────────────────────────────────────────────────────────────
DEFAULT_OUTPUT_DIR  = "liteparse_engine/output"
CACHE_DIR_NAME      = "cache"               # <output>/cache/<pdf_sig>/page_NNN.json
PAGES_DIR_NAME      = "pages"               # public per-page output
INDEX_FILE_NAME     = "_liteparse_index.json"
PAGE_FILE_FMT       = "page_{page:03d}.json"

# ── Per-call flags forwarded to `lit parse` ──────────────────────────────────
# Verified against the real v1.5.3 binary via `lit parse --help`. Anything
# not in this allowlist is dropped from ``DEFAULT_LIT_FLAGS`` / overrides
# so a future minor version that adds incompatible flags doesn't break us.
# Update this set when you upgrade @llamaindex/liteparse and re-test.
SUPPORTED_LIT_FLAGS = {
    "--format",            # json | text
    "--no-ocr",            # disable OCR entirely (recommended for offline)
    "--ocr-server-url",    # point Tesseract at a local OCR HTTP server
    "--ocr-language",      # OCR language(s), default "en"
    "--num-workers",       # parallel page workers (default CPU-1)
    "--max-pages",         # cap on parsed pages
    "--target-pages",      # subset, e.g. "1-5,10,15-20"
    "--dpi",               # render DPI (default 150)
    "--no-precise-bbox",   # speed-up; we keep precise bbox ON
    "--preserve-small-text",
    "--password",          # for encrypted PDFs
    "--config",            # JSON config file
    "--quiet",
    "-q",
}

# Sensible defaults — most projects want this exact set. Verified flags only.
#
# IMPORTANT: ``--no-ocr`` is in defaults. When ``lit`` runs WITHOUT
# ``--no-ocr``, it falls back to tesseract.js for image-only pages,
# and tesseract.js has a hardcoded CDN fetch for its language-data
# files (cdn.jsdelivr.net) when ``TESSDATA_PREFIX`` is not set. That
# CDN fetch fails in air-gapped deployments — the exact failure mode
# this project is built to avoid.
#
# PaddleOCR (via ``pdf_parser/extractors/ocr_router.py``) already
# handles scanned pages with local model weights, so LiteParse's
# tesseract.js path is both redundant AND a network-attack surface.
#
# Operators who genuinely want LiteParse's OCR path can opt back in
# by setting ``LITEPARSE_ENABLE_OCR=1`` AND
# ``TESSDATA_PREFIX=<path-to-bundled-tessdata>`` together. The runner
# enforces both being set before dropping the --no-ocr flag.
DEFAULT_LIT_FLAGS: list[str] = [
    "--format", "json",
    "--no-ocr",
    "--quiet",
]

# Optional opt-in: set LITEPARSE_ENABLE_OCR=1 + TESSDATA_PREFIX=... to
# drop the ``--no-ocr`` default and re-enable LiteParse's OCR path.
LITEPARSE_ENABLE_OCR_ENV = "LITEPARSE_ENABLE_OCR"
LITEPARSE_TESSDATA_PREFIX_ENV = "TESSDATA_PREFIX"

# Filename inside the per-PDF cache dir where the raw LiteParse output
# lives before splitting. v1.5.3's --output writes a single JSON file.
LITEPARSE_RAW_OUTPUT_NAME = "liteparse_output.json"

# ── Cache invalidation ───────────────────────────────────────────────────────
# Cache key components: file size + mtime. If either changes, re-parse.
PDF_CACHE_KEY_PARTS = ("size", "mtime")

# ── Concurrency ──────────────────────────────────────────────────────────────
# We do one `lit parse` call per PDF (LiteParse handles per-page work
# internally). The number below is the max number of concurrent
# subprocesses across batches — meaningful only when run_engine.py is fed
# multiple PDFs.
MAX_CONCURRENT_PDFS = max(1, int(
    os.environ.get("LITEPARSE_MAX_CONCURRENT", "1")
))


def output_dir() -> str:
    return os.environ.get("LITEPARSE_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)


def resolved_binary_path() -> str | None:
    """Return absolute path to the lit binary, or None when not found.

    Uses ``shutil.which`` to honour PATH. When ``LITEPARSE_BIN`` is set
    to an absolute path, returns it iff the file is executable; else None.
    """
    cand = LITEPARSE_BIN
    if os.path.isabs(cand):
        return cand if (os.path.isfile(cand) and os.access(cand, os.X_OK)) else None
    return shutil.which(cand)
