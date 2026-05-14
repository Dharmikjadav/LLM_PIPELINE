"""
Load structured page data produced by the PDF Parser Engine (Step 1).

Accepts either:
  - a path to all_pages.json   (single combined file), or
  - a path to a directory      (scans for page_NNN.json files in order).
"""

from __future__ import annotations

import glob
import json
import os


def load_pages(input_path: str) -> list[dict]:
    """Return a list of page-dicts sorted by page_number.

    Args:
        input_path: Path to all_pages.json OR to the directory containing
                    page_NNN.json files.

    Returns:
        Ordered list of page dicts (one per page).

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If no valid page JSON files are found.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input not found: {input_path!r}")

    if os.path.isfile(input_path):
        return _load_combined(input_path)
    return _load_directory(input_path)


def _load_combined(filepath: str) -> list[dict]:
    with open(filepath, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {filepath!r}, got {type(data).__name__}")
    return sorted(data, key=lambda p: p.get("page_number", 0))


def _load_directory(dirpath: str) -> list[dict]:
    pattern = os.path.join(dirpath, "page_*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        raise ValueError(f"No page_NNN.json files found in {dirpath!r}")

    pages: list[dict] = []
    for fp in files:
        with open(fp, encoding="utf-8") as fh:
            pages.append(json.load(fh))
    return sorted(pages, key=lambda p: p.get("page_number", 0))


def extract_all_headings(pages: list[dict]) -> list[dict]:
    """Flatten headings from all pages into a single ordered list.

    Each heading dict gains a top-level ``page_number`` key so downstream
    components do not need to look it up.

    Returns:
        List of heading dicts with keys:
            page_number, text, level, font_size, is_bold, bbox
    """
    result: list[dict] = []
    for page in pages:
        pnum = page.get("page_number", 0)
        for h in page.get("headings", []):
            result.append({
                "page_number": pnum,
                "text": h.get("text", "").strip(),
                "level": h.get("level", 3),        # 1=H1, 2=H2, 3=H3 from Step 1
                "font_size": h.get("font_size", 0.0),
                "is_bold": h.get("is_bold", False),
                "bbox": h.get("bbox", [0.0, 0.0, 0.0, 0.0]),
            })
    # Remove blanks.
    return [h for h in result if h["text"]]
