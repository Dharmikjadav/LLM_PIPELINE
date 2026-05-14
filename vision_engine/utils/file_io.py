"""
File I/O helpers for persisting image analysis results to disk.
"""

from __future__ import annotations

import json
import os

from vision_engine.models.image_analysis import ImageAnalysis


def ensure_dirs(base_dir: str) -> tuple[str, str]:
    """Create output sub-directories and return (json_dir, images_dir).

    Args:
        base_dir: Root output directory (e.g. "vision_engine/output").

    Returns:
        (json_dir, images_dir) paths (created if they do not exist).
    """
    json_dir   = os.path.join(base_dir, "json")
    images_dir = os.path.join(base_dir, "images")
    os.makedirs(json_dir,   exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    return json_dir, images_dir


def save_analysis_json(analysis: ImageAnalysis, json_dir: str) -> str:
    """Serialise one ImageAnalysis to its own JSON file.

    Filename pattern: ``img_p{page:03d}_{idx:03d}.json``

    Args:
        analysis: The analysis to save.
        json_dir: Directory to write into.

    Returns:
        Path of the written file.
    """
    parts = analysis.image_id.split("_")
    if len(parts) >= 3:
        try:
            page = int(parts[1])
            idx  = int(parts[2])
            filename = f"img_p{page:03d}_{idx:03d}.json"
        except ValueError:
            filename = f"{analysis.image_id}.json"
    else:
        filename = f"{analysis.image_id}.json"

    path = os.path.join(json_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(analysis.to_dict(), f, ensure_ascii=False, indent=2)
    return path


def save_combined_json(analyses: list[ImageAnalysis], json_dir: str) -> str:
    """Write all analyses to a single ``all_images.json`` file.

    Args:
        analyses: All image analyses from the document.
        json_dir: Directory to write into.

    Returns:
        Path of the written file.
    """
    path = os.path.join(json_dir, "all_images.json")
    data = {
        "total_images": len(analyses),
        "images": [a.to_dict() for a in analyses],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path
