"""
File I/O helpers: directory creation and JSON persistence.
"""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pdf_parser.models.page_data import PageData


def ensure_dirs(base_output_dir: str) -> tuple[str, str]:
    """Create output/images and output/json under *base_output_dir*.

    Returns:
        (images_dir, json_dir) absolute paths.
    """
    images_dir = os.path.join(base_output_dir, "images")
    json_dir = os.path.join(base_output_dir, "json")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(json_dir, exist_ok=True)
    return images_dir, json_dir


def save_page_json(page_data: "PageData", json_dir: str) -> str:
    """Persist a single PageData as page_NNN.json.

    Returns:
        Absolute path of the written file.
    """
    filename = f"page_{page_data.page_number:03d}.json"
    filepath = os.path.join(json_dir, filename)
    with open(filepath, "w", encoding="utf-8") as fh:
        json.dump(page_data.to_dict(), fh, ensure_ascii=False, indent=2)
    return filepath


def save_combined_json(all_pages: list["PageData"], json_dir: str) -> str:
    """Persist all pages as a single all_pages.json array.

    Returns:
        Absolute path of the written file.
    """
    filepath = os.path.join(json_dir, "all_pages.json")
    payload = [p.to_dict() for p in all_pages]
    with open(filepath, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return filepath
