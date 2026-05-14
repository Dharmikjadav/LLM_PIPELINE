"""
File I/O helpers for persisting extracted tables to disk.
"""

from __future__ import annotations

import json
import os

from table_engine.models.table_data import ExtractedTable


def ensure_dirs(base_dir: str) -> tuple[str, str]:
    """Create output sub-directories and return (json_dir, images_dir).

    Args:
        base_dir: Root output directory (e.g. "table_engine/output").

    Returns:
        (json_dir, images_dir) absolute paths (created if needed).
    """
    json_dir   = os.path.join(base_dir, "json")
    images_dir = os.path.join(base_dir, "images")
    os.makedirs(json_dir,   exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    return json_dir, images_dir


def save_table_json(table: ExtractedTable, json_dir: str) -> str:
    """Serialise one table to its own JSON file.

    Filename pattern: ``tbl_p{page:03d}_{idx:03d}.json``

    Args:
        table:    The table to save.
        json_dir: Directory to write into.

    Returns:
        Path of the written file.
    """
    # Extract page and idx from table_id ("tbl_010_03" → page=10, idx=3).
    parts = table.table_id.split("_")
    if len(parts) >= 3:
        try:
            page = int(parts[1])
            idx  = int(parts[2])
            filename = f"tbl_p{page:03d}_{idx:03d}.json"
        except ValueError:
            filename = f"{table.table_id}.json"
    else:
        filename = f"{table.table_id}.json"

    path = os.path.join(json_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(table.to_dict(), f, ensure_ascii=False, indent=2)
    return path


def save_combined_json(tables: list[ExtractedTable], json_dir: str) -> str:
    """Write all tables to a single ``all_tables.json`` file.

    Args:
        tables:   All extracted tables from the document.
        json_dir: Directory to write into.

    Returns:
        Path of the written file.
    """
    path = os.path.join(json_dir, "all_tables.json")
    data = {
        "total_tables": len(tables),
        "tables": [t.to_dict() for t in tables],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path
