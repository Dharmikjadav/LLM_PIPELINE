"""
Lightweight stage-completion cache.

Each pipeline stage drops a small ``_done.json`` marker in its output
directory containing a payload (input PDF, mtime, etc.). On rerun, callers
can ask ``is_done(out_dir, marker, expected)`` and skip the stage when the
recorded payload matches the expected one.

This is *not* a content-addressed cache — it's a deliberate "skip if
already computed" check that lets ``run_pipeline.py --from-cache`` resume
after partial failures or rerun cheaply on the same PDF.
"""

from __future__ import annotations

import json
import os
from typing import Any


# ── Marker location ─────────────────────────────────────────────────────────

def _marker_path(out_dir: str, marker: str) -> str:
    return os.path.join(out_dir, f"_done_{marker}.json")


# ── Public API ───────────────────────────────────────────────────────────────

def is_done(
    out_dir: str,
    marker: str,
    expected_payload: dict[str, Any] | None = None,
) -> bool:
    """Return True if a previous run completed this stage with matching inputs.

    Args:
        out_dir:          Where the stage writes its output.
        marker:           Stage name, e.g. ``"pdf_parser"``, ``"vision"``.
        expected_payload: Optional dict of inputs that must match for the
                          cache to be honoured. If ``None``, any marker
                          counts as done. If provided, every key must equal
                          the recorded value or the cache miss-fires.

    Returns:
        True if the marker exists AND the recorded payload matches.
    """
    path = _marker_path(out_dir, marker)
    if not os.path.isfile(path):
        return False
    if not expected_payload:
        return True
    try:
        with open(path, encoding="utf-8") as f:
            recorded = json.load(f)
    except Exception:
        return False
    for k, v in expected_payload.items():
        if recorded.get(k) != v:
            return False
    return True


def mark_done(
    out_dir: str,
    marker: str,
    payload: dict[str, Any] | None = None,
) -> str:
    """Write the completion marker. Caller is responsible for output_dir existing."""
    os.makedirs(out_dir, exist_ok=True)
    path = _marker_path(out_dir, marker)
    body = dict(payload or {})
    body.setdefault("marker", marker)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=2)
    return path


def clear_marker(out_dir: str, marker: str) -> bool:
    """Delete a marker (forces the next run to recompute). Returns True on delete."""
    path = _marker_path(out_dir, marker)
    if os.path.isfile(path):
        try:
            os.remove(path)
            return True
        except Exception:
            return False
    return False


def pdf_signature(pdf_path: str) -> dict[str, Any]:
    """Build the canonical 'inputs match' payload for a given PDF.

    Combines path, byte size, and mtime — cheap to compute, more reliable
    than a content hash for our purposes (a touched-but-unchanged file
    legitimately invalidates the cache).
    """
    try:
        st = os.stat(pdf_path)
        return {
            "pdf_path": os.path.abspath(pdf_path),
            "size":     st.st_size,
            "mtime":    int(st.st_mtime),
        }
    except OSError:
        return {"pdf_path": os.path.abspath(pdf_path)}
