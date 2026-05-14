"""
Load the Step-2 hierarchy.json and the Step-1 page JSONs.

Step-2 hierarchy.json schema:
{
    "total_pages": int,
    "children": [ { node dict with "children": [...] }, ... ]
}

We also optionally load Step-1 page text so the summarizer can pull
full page content (not just the short text_snippet).
"""

from __future__ import annotations

import glob
import json
import os


def load_hierarchy(hierarchy_path: str) -> dict:
    """Load Step-2 hierarchy.json.

    Args:
        hierarchy_path: Path to hierarchy.json produced by Step 2.

    Returns:
        Dict with keys ``total_pages`` and ``children``.
    """
    if not os.path.isfile(hierarchy_path):
        raise FileNotFoundError(f"hierarchy.json not found: {hierarchy_path!r}")
    with open(hierarchy_path, encoding="utf-8") as fh:
        return json.load(fh)


def load_page_texts(pages_path: str) -> dict[int, str]:
    """Load raw_text per page from Step-1 JSON output.

    Args:
        pages_path: Path to all_pages.json OR directory of page_NNN.json files.

    Returns:
        Dict mapping page_number → raw_text string.
        Returns empty dict if path does not exist (summaries fall back to snippets).
    """
    if not os.path.exists(pages_path):
        return {}

    if os.path.isfile(pages_path):
        with open(pages_path, encoding="utf-8") as fh:
            pages = json.load(fh)
    else:
        files = sorted(glob.glob(os.path.join(pages_path, "page_*.json")))
        pages = []
        for fp in files:
            with open(fp, encoding="utf-8") as fh:
                pages.append(json.load(fh))

    return {p["page_number"]: p.get("raw_text", "") for p in pages}
