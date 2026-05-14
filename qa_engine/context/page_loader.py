"""
Load page content from the output directories of prior pipeline steps.

When the QA engine receives a SearchResult with only node summaries (no full
text), this module enriches each page with:
- Full page text from pdf_parser output
- Extracted tables from table_engine output
- Image analyses from vision_engine output

All lookups are best-effort: missing files are silently skipped and the engine
falls back to whatever content is already in the RetrievedPage.
"""

from __future__ import annotations

import glob
import json
import os
import warnings
from functools import lru_cache
from typing import Any

from qa_engine.models.qa_request import RetrievedPage


# ── Cache layer ───────────────────────────────────────────────────────────────
# enrich_page() is called up to MAX_PAGES_IN_CONTEXT (4) times per QA call,
# and each loader re-parsed the same JSON from disk every invocation. For
# docs where only all_pages.json exists (no per-page files), every page
# lookup re-parsed the *entire* combined file — typically 1-5 MB. Caching
# below saves the disk + parse cost on repeat hits within the same process.
#
# Mutation safety: cached entries are SHARED — callers must treat returned
# dicts/lists as read-only. The existing enrich_page path either re-wraps
# tables/images into new lists or assigns directly into RetrievedPage
# attributes without mutating the source dicts, so this is safe in practice.

@lru_cache(maxsize=512)
def _cached_per_page(page_num: int, pages_dir: str) -> dict[str, Any] | None:
    """Disk-cached read of a single per-page JSON file."""
    direct = os.path.join(pages_dir, "json", f"page_{page_num:03d}.json")
    if not os.path.exists(direct):
        return None
    try:
        with open(direct, encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        warnings.warn(f"[page_loader] cannot read {direct}: {exc}")
        return None


@lru_cache(maxsize=8)
def _cached_all_pages(pages_dir: str) -> list[dict[str, Any]] | None:
    """Disk-cached read of the combined all_pages.json fallback file.

    maxsize=8 because real workloads have at most a handful of distinct
    pages_dirs in flight (single-doc + a corpus of a few docs).
    """
    combined = os.path.join(pages_dir, "json", "all_pages.json")
    if not os.path.exists(combined):
        return None
    try:
        with open(combined, encoding="utf-8") as f:
            data = json.load(f)
        return data.get("pages", data) if isinstance(data, dict) else data
    except Exception as exc:
        warnings.warn(f"[page_loader] cannot read {combined}: {exc}")
        return None


@lru_cache(maxsize=512)
def _cached_per_table(pattern: str) -> tuple[dict[str, Any], ...]:
    """Disk-cached glob+read of per-table JSON files. Tuple = immutable cache."""
    out: list[dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path, encoding="utf-8") as f:
                out.append(json.load(f))
        except Exception as exc:
            warnings.warn(f"[page_loader] cannot read {path}: {exc}")
    return tuple(out)


@lru_cache(maxsize=8)
def _cached_all_tables(tables_dir: str) -> tuple[dict[str, Any], ...] | None:
    combined = os.path.join(tables_dir, "json", "all_tables.json")
    if not os.path.exists(combined):
        return None
    try:
        with open(combined, encoding="utf-8") as f:
            data = json.load(f)
        return tuple(data.get("tables", []))
    except Exception as exc:
        warnings.warn(f"[page_loader] cannot read {combined}: {exc}")
        return None


@lru_cache(maxsize=512)
def _cached_per_image(pattern: str) -> tuple[dict[str, Any], ...]:
    out: list[dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path, encoding="utf-8") as f:
                out.append(json.load(f))
        except Exception as exc:
            warnings.warn(f"[page_loader] cannot read {path}: {exc}")
    return tuple(out)


@lru_cache(maxsize=8)
def _cached_all_images(images_dir: str) -> tuple[dict[str, Any], ...] | None:
    combined = os.path.join(images_dir, "json", "all_images.json")
    if not os.path.exists(combined):
        return None
    try:
        with open(combined, encoding="utf-8") as f:
            data = json.load(f)
        return tuple(data.get("images", []))
    except Exception as exc:
        warnings.warn(f"[page_loader] cannot read {combined}: {exc}")
        return None


def clear_page_loader_caches() -> None:
    """Invalidate all caches. Call after re-running an indexing stage."""
    _cached_per_page.cache_clear()
    _cached_all_pages.cache_clear()
    _cached_per_table.cache_clear()
    _cached_all_tables.cache_clear()
    _cached_per_image.cache_clear()
    _cached_all_images.cache_clear()


# ── Page text loaders ──────────────────────────────────────────────────────────

def load_page_from_json(page_num: int, pages_dir: str) -> dict[str, Any] | None:
    """Load a single page's JSON from pdf_parser output.

    Tries:
    1. ``pages_dir/json/page_{page_num:03d}.json``
    2. ``pages_dir/json/all_pages.json`` → extract matching page

    Returns:
        Page dict with `raw_text`, `headings`, `tables`, `images`, etc.
        None if not found.

    The result is cached and returned by reference — callers must treat
    it as read-only.
    """
    direct = _cached_per_page(page_num, pages_dir)
    if direct is not None:
        return direct

    pages_list = _cached_all_pages(pages_dir)
    if pages_list:
        for p in pages_list:
            if p.get("page_number") == page_num:
                return p

    return None


def extract_page_text(page_data: dict[str, Any]) -> str:
    """Extract readable text from a page dict."""
    # pdf_parser stores text as "raw_text"; hierarchy stores it as "text_snippet".
    for key in ("raw_text", "text", "text_snippet", "content"):
        val = page_data.get(key, "")
        if val and val.strip():
            return val.strip()
    return ""


def _append_bullets(text: str, bullet_groups: list[dict[str, Any]]) -> str:
    """Append rendered bullet groups to ``text`` for LLM consumption.

    Returns the original text untouched when there are no groups so we
    don't introduce trailing whitespace on bullet-free pages.
    """
    if not bullet_groups:
        return text
    blocks: list[str] = []
    for group in bullet_groups:
        section = (group.get("section") or "").strip()
        marker = group.get("marker") or "•"
        points = [p for p in (group.get("points") or []) if p]
        if not points:
            continue
        body = "\n".join(f"{marker} {p}" for p in points)
        blocks.append(f"{section}\n{body}".strip() if section else body)
    if not blocks:
        return text
    suffix = "\n\n".join(blocks)
    return f"{text}\n\n{suffix}".strip() if text else suffix


# ── Table loaders ──────────────────────────────────────────────────────────────

def load_tables_for_page(page_num: int, tables_dir: str) -> list[dict[str, Any]]:
    """Load all table JSON files for a specific page from table_engine output.

    Tries:
    1. Glob ``tables_dir/json/tbl_p{page_num:03d}_*.json``
    2. ``tables_dir/json/all_tables.json`` → filter by page_number

    Returns a fresh list each call, but its dict members are cache-shared
    and must be treated as read-only.
    """
    pattern = os.path.join(tables_dir, "json", f"tbl_p{page_num:03d}_*.json")
    cached = _cached_per_table(pattern)
    if cached:
        return list(cached)

    all_tables = _cached_all_tables(tables_dir)
    if all_tables:
        return [t for t in all_tables if t.get("page_number") == page_num]

    return []


# ── Image analysis loaders ─────────────────────────────────────────────────────

def load_images_for_page(page_num: int, images_dir: str) -> list[dict[str, Any]]:
    """Load all image analysis JSON files for a specific page from vision_engine output.

    Tries:
    1. Glob ``images_dir/json/img_p{page_num:03d}_*.json``
    2. ``images_dir/json/all_images.json`` → filter by page_number

    Returns a fresh list each call, but its dict members are cache-shared
    and must be treated as read-only.
    """
    pattern = os.path.join(images_dir, "json", f"img_p{page_num:03d}_*.json")
    cached = _cached_per_image(pattern)
    if cached:
        return list(cached)

    all_images = _cached_all_images(images_dir)
    if all_images:
        return [img for img in all_images if img.get("page_number") == page_num]

    return []


# ── High-level enrichment ─────────────────────────────────────────────────────

_WARNED_MISSING_DIRS: set[str] = set()


def enrich_page(
    page: RetrievedPage,
    pages_dir: str | None = None,
    tables_dir: str | None = None,
    images_dir: str | None = None,
) -> RetrievedPage:
    """Fill text / tables / images for a RetrievedPage from pipeline output dirs.

    Only updates fields that are currently empty.
    """
    pnum = page.page_number

    # One-time diagnostic when an output dir is referenced but its json
    # subdir doesn't exist. Without this, a wrong --pages-dir value just
    # produced empty page.text and the QA engine returned NOT_FOUND with
    # no hint of the actual cause.
    for label, d in (("pages_dir", pages_dir),
                     ("tables_dir", tables_dir),
                     ("images_dir", images_dir)):
        if d and not os.path.isdir(os.path.join(d, "json")):
            key = f"{label}:{d}"
            if key not in _WARNED_MISSING_DIRS:
                _WARNED_MISSING_DIRS.add(key)
                warnings.warn(
                    f"[page_loader] {label}={d!r} has no json/ subdir — "
                    f"page enrichment will silently produce empty evidence "
                    f"and answers will degrade to NOT_FOUND. Did the "
                    f"corresponding pipeline stage run for this document?",
                    stacklevel=2,
                )

    if pages_dir and not page.text:
        page_data = load_page_from_json(pnum, pages_dir)
        if page_data:
            page.text = extract_page_text(page_data)
            # Append any bullet groups so the LLM sees them as structured
            # points rather than prose. pdf_parser writes these via
            # bullet_extractor.extract_bullets; they're page-scoped so the
            # citation logic still resolves correctly.
            page.text = _append_bullets(page.text, page_data.get("bullets", []))
            # Also pull tables/images from pdf_parser if table/image engines not available.
            if not page.tables:
                raw_tables = page_data.get("tables", [])
                page.tables = [t if isinstance(t, dict) else vars(t) for t in raw_tables]
            if not page.images:
                raw_images = page_data.get("images", [])
                page.images = [i if isinstance(i, dict) else vars(i) for i in raw_images]

    if tables_dir and not page.tables:
        page.tables = load_tables_for_page(pnum, tables_dir)

    if images_dir and not page.images:
        page.images = load_images_for_page(pnum, images_dir)

    return page


def _attribute_page(
    node: dict[str, Any],
    pnum: int,
    parent_chain: list[str],
) -> tuple[str, str]:
    """Walk into ``node.children`` to find the deepest descendant containing
    ``pnum``. Returns ``(section_title, parent_chain_str)`` for that page so
    the assembler can render "Parent > Sub > Section — Page N".

    When no child contains the page, the current node owns it.
    """
    children = node.get("children") or []
    for child in children:
        cstart = int(child.get("start_page", 0))
        cend = int(child.get("end_page", cstart))
        if cstart <= pnum <= cend:
            this_title = str(node.get("title", ""))
            new_chain = parent_chain + ([this_title] if this_title else [])
            return _attribute_page(child, pnum, new_chain)
    parent_str = " > ".join(t for t in parent_chain if t)
    return (str(node.get("title", "")), parent_str)


def build_retrieved_pages(
    search_result: dict[str, Any],
    pages_dir: str | None = None,
    tables_dir: str | None = None,
    images_dir: str | None = None,
) -> list[RetrievedPage]:
    """Build and enrich RetrievedPage list from a SearchResult dict.

    Iterates selected_nodes, expands multi-page nodes into individual pages,
    and enriches each from the pipeline output directories. For each page,
    the deepest containing child node is used as the page's section, with
    its ancestor chain stored on ``parent_section``.
    """
    from qa_engine.models.qa_request import RetrievedPage as RP  # noqa: PLC0415

    nodes = search_result.get("selected_nodes", [])
    pages: list[RetrievedPage] = []

    for node in nodes:
        start = int(node.get("start_page", 0))
        end   = int(node.get("end_page", start))
        summary = str(node.get("summary", ""))
        score   = float(node.get("score", 0.0))

        # For wide page ranges, only load the first MAX_PAGES_IN_CONTEXT pages.
        from qa_engine import config  # noqa: PLC0415
        page_nums = list(range(start, end + 1))[: config.MAX_PAGES_IN_CONTEXT]

        for pnum in page_nums:
            section, parent_section = _attribute_page(node, pnum, [])
            page = RP(
                page_number=pnum,
                section=section,
                parent_section=parent_section,
                node_summary=summary if pnum == start else "",
                score=score,
            )
            enrich_page(page, pages_dir, tables_dir, images_dir)
            pages.append(page)

    return pages
