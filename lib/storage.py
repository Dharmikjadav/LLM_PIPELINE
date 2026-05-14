"""
Storage abstraction — filesystem today, MongoDB tomorrow.

The pipeline currently reads and writes JSON files directly via ``open()``,
``glob()``, etc. This module introduces a thin protocol so existing code can
keep its filesystem behaviour while a future MongoDB backend can be slotted
in by swapping a single factory.

Scope of the seam
─────────────────
We expose only what the pipeline actually needs across modules:

  - ``read_json(path) -> dict``        (page JSONs, tree JSONs, doc_meta)
  - ``write_json(path, data)``         (saves)
  - ``list_files(dir, pattern)``       (replaces glob.glob)
  - ``exists(path)``                   (replaces os.path.exists)

That's enough to migrate every loader without touching extraction logic.

Configure via env var
─────────────────────
  STORAGE_BACKEND=filesystem   (default)
  STORAGE_BACKEND=mongodb      (Phase C — see lib.mongo_storage)
"""

from __future__ import annotations

import glob as _glob
import json
import os
from typing import Any, Iterable, Protocol


# ── Protocol ────────────────────────────────────────────────────────────────

class Storage(Protocol):
    """The minimum interface every backend must satisfy."""

    def exists(self, path: str) -> bool: ...
    def read_json(self, path: str) -> dict[str, Any]: ...
    def write_json(self, path: str, data: dict[str, Any]) -> str: ...
    def list_files(self, directory: str, pattern: str = "*") -> list[str]: ...


# ── Filesystem implementation (current behaviour, no semantic change) ───────

class FilesystemStorage:
    """Backed by the local disk — identical to the current pipeline behaviour."""

    def exists(self, path: str) -> bool:
        return os.path.exists(path)

    def read_json(self, path: str) -> dict[str, Any]:
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def write_json(self, path: str, data: dict[str, Any]) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return path

    def list_files(self, directory: str, pattern: str = "*") -> list[str]:
        return sorted(_glob.glob(os.path.join(directory, pattern)))

    def __repr__(self) -> str:
        return "FilesystemStorage()"


# ── Factory + module-level default ───────────────────────────────────────────

def _select_backend(name: str) -> Storage:
    name = (name or "filesystem").lower().strip()
    if name in ("filesystem", "fs", "local", ""):
        return FilesystemStorage()
    if name in ("mongo", "mongodb"):
        try:
            from lib.mongo_storage import MongoStorage  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "STORAGE_BACKEND=mongodb requested but lib/mongo_storage.py is "
                "not configured. See lib/storage.py docstring for setup steps."
            ) from exc
        return MongoStorage()
    raise ValueError(f"Unknown STORAGE_BACKEND: {name!r}")


def get_default_storage() -> Storage:
    """Return the storage backend selected by ``$STORAGE_BACKEND``."""
    return _select_backend(os.environ.get("STORAGE_BACKEND", "filesystem"))


# Convenience: a module-level default for callers that don't want to pass a
# Storage instance around. Most existing code paths can keep using `open()`
# directly — this exists so new code has a clean migration target.
default_storage: Storage = get_default_storage()
