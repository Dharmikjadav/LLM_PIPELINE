"""Walks the on-disk pipeline artifacts and builds in-memory FAISS indexes.

Reuses the page-loader from the QA engine so the embedded text matches
exactly what gets sent to the LLM at answer time. Produces one
``DocEmbeddings`` instance per document.
"""

from __future__ import annotations

import glob
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hybrid_retrieval import config
from hybrid_retrieval.faiss_index import HybridIndex


@dataclass
class DocEmbeddings:
    """All embeddings for one document, kept in memory only."""

    doc_id: str
    text_index: HybridIndex
    image_index: HybridIndex | None       # None when CLIP failed to load
    page_count: int
    text_vector_count: int
    image_vector_count: int
    built_at: float
    last_access: float
    pdf_signature: tuple[int, float] | None = None  # (size, mtime) — invalidates
    build_seconds: float = 0.0


# ── Internal helpers ────────────────────────────────────────────────────────

_PARA_SPLIT_RE = re.compile(r"\n\s*\n+")


def _split_paragraphs(text: str, max_chars: int) -> list[str]:
    """Split on blank lines, then chunk anything still over ``max_chars``."""
    if not text:
        return []
    out: list[str] = []
    for chunk in _PARA_SPLIT_RE.split(text):
        chunk = chunk.strip()
        if not chunk:
            continue
        if len(chunk) <= max_chars:
            out.append(chunk)
            continue
        # Long blocks: split at sentence boundaries first, then hard cut.
        cursor = 0
        while cursor < len(chunk):
            window = chunk[cursor:cursor + max_chars]
            if cursor + max_chars >= len(chunk):
                out.append(window.strip())
                break
            tail = max(window.rfind(". "), window.rfind("\n"))
            cut = tail + 1 if tail >= max_chars * 0.5 else max_chars
            out.append(chunk[cursor:cursor + cut].strip())
            cursor += cut
    return [c for c in out if c]


def _load_page(pages_dir: str, page_num: int) -> dict[str, Any]:
    path = os.path.join(pages_dir, "json", f"page_{page_num:03d}.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f) or {}
    except Exception:
        return {}


def _list_page_numbers(pages_dir: str) -> list[int]:
    paths = sorted(glob.glob(os.path.join(pages_dir, "json", "page_*.json")))
    pnums: list[int] = []
    for p in paths:
        try:
            pnums.append(int(os.path.basename(p)[5:8]))
        except ValueError:
            continue
    return pnums


def _load_tables_for_page(tables_dir: str, page_num: int) -> list[dict[str, Any]]:
    pattern = os.path.join(tables_dir, "json", f"tbl_p{page_num:03d}_*.json")
    out: list[dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path, encoding="utf-8") as f:
                out.append(json.load(f))
        except Exception:
            continue
    return out


def _load_images_for_page(images_dir: str, page_num: int) -> list[dict[str, Any]]:
    pattern = os.path.join(images_dir, "json", f"img_p{page_num:03d}_*.json")
    out: list[dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path, encoding="utf-8") as f:
                out.append(json.load(f))
        except Exception:
            continue
    # Fall back to combined all_images.json — older pipelines wrote only that.
    if not out:
        combined = os.path.join(images_dir, "json", "all_images.json")
        if os.path.exists(combined):
            try:
                with open(combined, encoding="utf-8") as f:
                    data = json.load(f) or {}
                for img in data.get("images", []) or []:
                    if int(img.get("page_number", 0)) == page_num:
                        out.append(img)
            except Exception:
                pass
    return out


def _table_snippet(t: dict[str, Any]) -> str:
    """One short string capturing the table's title + first few cells.

    Mirrors the fact-list rendering the QA engine uses so the embedding
    space sees what the LLM sees.
    """
    title = str(t.get("title", "")).strip()
    parts: list[str] = []
    if title:
        parts.append(title)
    cells = t.get("cells") or []
    for c in cells[:10]:
        rl = str(c.get("row_label", "")).strip()
        ch = str(c.get("column_header", "")).strip()
        v  = str(c.get("value", "")).strip()
        if v:
            parts.append(f"{rl} {ch} {v}".strip())
    if not cells:
        # Fall back to header keys + first row value.
        headers = t.get("headers") or []
        for row in (t.get("rows_keyed") or [])[:3]:
            for h in headers[:6]:
                v = str(row.get(h, "")).strip()
                if v:
                    parts.append(f"{h} {v}")
    return " | ".join(parts).strip()[: config.MAX_TEXT_CHARS]


def _image_snippet(img: dict[str, Any]) -> str:
    """Text fingerprint of a chart for the BGE-M3 text index. CLIP gets the
    image itself separately."""
    parts: list[str] = []
    title = str(img.get("title", "")).strip()
    if title:
        parts.append(title)
    summary = str(img.get("summary", "")).strip()
    if summary:
        parts.append(summary)
    insights = img.get("insights") or []
    for ins in insights[:3]:
        if isinstance(ins, str) and ins.strip():
            parts.append(ins.strip())
    # Structured chart fields (added in the previous optimization phase).
    chart_type = str(img.get("chart_type", "")).strip()
    trend = str(img.get("trend", "")).strip()
    if chart_type:
        parts.append(f"chart_type={chart_type}")
    if trend:
        parts.append(f"trend={trend}")
    return " | ".join(parts).strip()[: config.MAX_TEXT_CHARS]


# ── Public API ──────────────────────────────────────────────────────────────

def build_doc_embeddings(
    doc_id: str,
    pages_dir: str,
    tables_dir: str,
    images_dir: str,
    pages: list[int] | None = None,
    pdf_signature: tuple[int, float] | None = None,
    verbose: bool = False,
) -> DocEmbeddings:
    """Build text + image FAISS indexes for one document.

    Lazy-loads the BGE-M3 text encoder and (when chart images exist) the
    CLIP encoder. Returns a fully populated ``DocEmbeddings``. Raises a
    clear error if heavy deps aren't installed (caller should guard with
    ``HYBRID_AVAILABLE``).
    """
    from hybrid_retrieval.models import TextEmbedder, ImageEmbedder  # noqa: PLC0415

    started = time.perf_counter()
    text_enc = TextEmbedder.get()
    text_index = HybridIndex(dim=text_enc.dim)

    page_nums = pages if pages is not None else _list_page_numbers(pages_dir)
    page_count = len(page_nums)

    text_chunks: list[str] = []
    text_payloads: list[dict[str, Any]] = []

    image_paths: list[str] = []
    image_payloads: list[dict[str, Any]] = []

    for pnum in page_nums:
        pdata = _load_page(pages_dir, pnum)
        raw_text = (pdata.get("raw_text") or pdata.get("text") or "").strip()
        for i, chunk in enumerate(_split_paragraphs(raw_text, config.MAX_TEXT_CHARS)):
            text_chunks.append(chunk)
            text_payloads.append({
                "page_number": pnum,
                "kind":        "paragraph",
                "source_id":   f"p{pnum:03d}_{i:02d}",
                "snippet":     chunk[:200],
            })

        for t in _load_tables_for_page(tables_dir, pnum):
            snippet = _table_snippet(t)
            if not snippet:
                continue
            text_chunks.append(snippet)
            text_payloads.append({
                "page_number": pnum,
                "kind":        "table",
                "source_id":   t.get("table_id", f"tbl_p{pnum:03d}"),
                "snippet":     snippet[:200],
            })

        for img in _load_images_for_page(images_dir, pnum):
            snippet = _image_snippet(img)
            if snippet:
                text_chunks.append(snippet)
                text_payloads.append({
                    "page_number": pnum,
                    "kind":        "chart_summary",
                    "source_id":   img.get("image_id", f"img_p{pnum:03d}"),
                    "snippet":     snippet[:200],
                })
            ipath = img.get("image_path") or ""
            if ipath and os.path.exists(ipath):
                image_paths.append(ipath)
                image_payloads.append({
                    "page_number": pnum,
                    "kind":        "image",
                    "source_id":   img.get("image_id", f"img_p{pnum:03d}"),
                    "snippet":     str(img.get("title", ""))[:200],
                })

    if text_chunks:
        if verbose:
            print(f"[hybrid] embedding {len(text_chunks)} text chunks "
                  f"with {text_enc.model_name} on {config.DEVICE} ...")
        vecs = text_enc.encode(text_chunks)
        text_index.add(vecs, text_payloads)

    image_index: HybridIndex | None = None
    image_vector_count = 0
    if image_paths:
        try:
            img_enc = ImageEmbedder.get()
            image_index = HybridIndex(dim=img_enc.dim)
            if verbose:
                print(f"[hybrid] embedding {len(image_paths)} chart images "
                      f"with {img_enc.model_name} on {config.DEVICE} ...")
            ivecs = img_enc.encode_images(image_paths)
            # encode_images may drop unloadable images; trim payloads to match.
            image_index.add(ivecs, image_payloads[: ivecs.shape[0]])
            image_vector_count = ivecs.shape[0]
        except Exception as exc:  # noqa: BLE001 — image embedding is optional
            import warnings  # noqa: PLC0415
            warnings.warn(f"[hybrid] CLIP encode failed: {exc}; "
                          f"continuing with text-only index")
            image_index = None
            image_vector_count = 0

    elapsed = time.perf_counter() - started
    now = time.time()
    if verbose:
        print(f"[hybrid] built doc_id={doc_id!r} "
              f"text={text_index.size} image={image_vector_count} "
              f"in {elapsed:.1f}s")

    return DocEmbeddings(
        doc_id=doc_id,
        text_index=text_index,
        image_index=image_index,
        page_count=page_count,
        text_vector_count=text_index.size,
        image_vector_count=image_vector_count,
        built_at=now,
        last_access=now,
        pdf_signature=pdf_signature,
        build_seconds=elapsed,
    )
