"""
Merge pdf_parser + table_engine + vision_engine outputs into a single
unified per-page JSON.

Reuses the already-tested merger logic in
[qa_engine/context/page_loader.py](qa_engine/context/page_loader.py) —
``enrich_page()`` reads all three output trees and stitches them into one
``RetrievedPage``. This module drives it offline and emits one file per page
in the shape the user's spec requested::

    {
      "page": 22,
      "headings": ["Business Mix"],
      "text": "...",
      "ocr_text": "...",
      "tables":  [...],
      "images":  [...],
      "source":  "pdf + ocr + tables + vision"
    }
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any

from qa_engine.context.page_loader import enrich_page, load_page_from_json
from qa_engine.models.qa_request import RetrievedPage


def _list_page_numbers(pages_dir: str) -> list[int]:
    """Return 1-based page numbers present in pages_dir/json/ (sorted)."""
    json_dir = os.path.join(pages_dir, "json")
    pattern  = os.path.join(json_dir, "page_*.json")
    nums: list[int] = []
    for path in glob.glob(pattern):
        base = os.path.basename(path)
        stem = base[len("page_"):-len(".json")]
        try:
            nums.append(int(stem))
        except ValueError:
            continue
    if nums:
        return sorted(set(nums))

    # Fallback: read all_pages.json for the list of page numbers.
    combined = os.path.join(json_dir, "all_pages.json")
    if os.path.exists(combined):
        try:
            with open(combined, encoding="utf-8") as f:
                data = json.load(f)
            pages_list = data.get("pages", data) if isinstance(data, dict) else data
            for p in pages_list:
                pn = p.get("page_number")
                if isinstance(pn, int):
                    nums.append(pn)
        except Exception:
            pass
    return sorted(set(nums))


def _build_unified_dict(
    page: RetrievedPage,
    raw_page_data: dict[str, Any] | None,
) -> dict[str, Any]:
    """Produce the user-spec JSON structure for one page."""
    headings: list[str] = []
    ocr_text: str = ""
    ocr_used: bool = False

    if raw_page_data:
        raw_headings = raw_page_data.get("headings") or []
        for h in raw_headings:
            if isinstance(h, str):
                headings.append(h)
            elif isinstance(h, dict):
                txt = h.get("text") or h.get("title") or ""
                if txt:
                    headings.append(txt)

        metadata = raw_page_data.get("metadata") or {}
        ocr_used = bool(metadata.get("ocr_used"))
        if ocr_used:
            # pdf_parser stores OCR text as raw_text when OCR fires.
            ocr_text = str(raw_page_data.get("raw_text", "")).strip()

    sources: list[str] = ["pdf"]
    if ocr_used:
        sources.append("ocr")
    if page.tables:
        sources.append("tables")
    if page.images:
        sources.append("vision")

    return {
        "page":     page.page_number,
        "headings": headings,
        "text":     page.text,
        "ocr_text": ocr_text,
        "tables":   page.tables,
        "images":   page.images,
        "source":   " + ".join(sources),
    }


def merge_all_pages(
    pages_dir:  str = "output",
    tables_dir: str = "table_engine/output",
    images_dir: str = "vision_engine/output",
    out_dir:    str = "output/unified",
    verbose:    bool = False,
) -> int:
    """Write one unified JSON per page and return the count written.

    Args:
        pages_dir:  pdf_parser output root (expects ``<dir>/json/page_NNN.json``).
        tables_dir: table_engine output root (expects ``<dir>/json/tbl_pNNN_*.json``).
        images_dir: vision_engine output root (expects ``<dir>/json/img_pNNN_*.json``).
        out_dir:    Where to write ``page_NNN.json`` unified files.
        verbose:    Print per-page progress.

    Returns:
        Number of pages written.
    """
    page_nums = _list_page_numbers(pages_dir)
    if not page_nums:
        if verbose:
            print(f"[page_merger] No page JSONs found under {pages_dir}/json/")
        return 0

    os.makedirs(out_dir, exist_ok=True)
    written = 0

    for pnum in page_nums:
        # Skeleton RetrievedPage; enrich_page fills text/tables/images from disk.
        page = RetrievedPage(page_number=pnum, section="")
        enrich_page(page, pages_dir, tables_dir, images_dir)

        raw = load_page_from_json(pnum, pages_dir)
        unified = _build_unified_dict(page, raw)

        out_path = os.path.join(out_dir, f"page_{pnum:03d}.json")
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(unified, f, ensure_ascii=False, indent=2)
            written += 1
            if verbose:
                print(f"  page {pnum:>4} | source={unified['source']:<30} | "
                      f"tables={len(unified['tables']):>2} | "
                      f"images={len(unified['images']):>2}")
        except Exception as exc:
            print(f"[page_merger] failed to write {out_path}: {exc}")

    if verbose:
        print(f"[page_merger] Wrote {written} unified page(s) → {out_dir}/")
    return written
