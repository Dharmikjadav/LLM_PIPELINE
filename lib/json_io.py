"""
Central JSON load / dump helpers.

Why
───
The codebase has ~15+ scattered ``with open(...) as f: json.load(f)`` blocks,
each wrapped in slightly-different try/except boilerplate. They diverge in:

- Whether a missing file raises, returns ``None``, or returns ``{}``.
- Whether parse errors are warned, logged, or silently swallowed.
- The encoding (most use utf-8 but a few omit it on Windows).
- The dump formatting (``indent=2`` vs default vs ``ensure_ascii=False``).

This module collapses the five most common patterns into two helpers so
callers stay focused on the data, not the I/O. Existing callers can
migrate incrementally; behaviour is intentionally permissive (returns
``None`` on missing/corrupt, warns once) to be a drop-in for the most
common existing pattern:

    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = None

becomes:

    data = load_json(path)

Streaming JSON (line-delimited) and Ollama NDJSON parsing are intentionally
NOT handled here — they have different semantics and live in their
respective modules.
"""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from typing import Any

__all__ = ["load_json", "dump_json", "load_json_strict", "atomic_dump_json"]


_WARNED_PATHS: set[str] = set()


def _warn_once(path: str, message: str) -> None:
    """Emit ``message`` via ``warnings.warn`` only the first time per path."""
    if path in _WARNED_PATHS:
        return
    _WARNED_PATHS.add(path)
    warnings.warn(message, stacklevel=3)


def load_json(path: str | os.PathLike, default: Any = None) -> Any:
    """Load ``path`` as JSON. Returns ``default`` on missing/corrupt file.

    Args:
        path:    File to read.
        default: Value to return when the file doesn't exist or can't be
                 parsed. Defaults to ``None`` — matches the most common
                 existing pattern in the repo.

    Warns once per path when a parse error occurs. A missing file is not
    warned because that's usually a valid "not yet built" state.
    """
    spath = os.fspath(path)
    if not os.path.exists(spath):
        return default
    try:
        with open(spath, encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        _warn_once(spath, f"[json_io] cannot parse {spath}: {exc}")
        return default
    except OSError as exc:
        _warn_once(spath, f"[json_io] cannot read {spath}: {exc}")
        return default


def load_json_strict(path: str | os.PathLike) -> Any:
    """Load ``path`` as JSON. Raises ``FileNotFoundError`` / ``ValueError`` on failure.

    Use when the caller wants to fail fast — e.g. a pipeline stage that
    cannot proceed without the file.
    """
    spath = os.fspath(path)
    if not os.path.exists(spath):
        raise FileNotFoundError(spath)
    with open(spath, encoding="utf-8") as f:
        return json.load(f)


def dump_json(
    path: str | os.PathLike,
    obj: Any,
    *,
    ensure_ascii: bool = False,
    indent: int | None = 2,
    sort_keys: bool = False,
) -> None:
    """Write ``obj`` to ``path`` as JSON, creating parent dirs as needed.

    Defaults match the project convention: human-readable indent=2,
    no ASCII escaping so currency / unicode chars round-trip, no key
    sorting (preserves dict insertion order from the producer).
    """
    spath = os.fspath(path)
    parent = os.path.dirname(spath)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(spath, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=ensure_ascii,
                  indent=indent, sort_keys=sort_keys)


def atomic_dump_json(
    path: str | os.PathLike,
    obj: Any,
    *,
    ensure_ascii: bool = False,
    indent: int | None = 2,
    sort_keys: bool = False,
) -> None:
    """Dump JSON atomically — readers never see a half-written file.

    Use when concurrent processes / threads might read the same path
    while the writer is in flight (e.g. ``output/relationships.json``,
    classification sidecars).
    """
    spath = os.fspath(path)
    parent = os.path.dirname(spath) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=".tmp_", suffix=".json", dir=parent,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=ensure_ascii,
                      indent=indent, sort_keys=sort_keys)
        os.replace(tmp_path, spath)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise
