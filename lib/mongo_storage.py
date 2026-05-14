"""
MongoDB backend for the storage seam (Phase C).

Loaded by ``lib/storage.py`` only when ``STORAGE_BACKEND=mongodb`` is set.
This file is *intentionally* importable without ``pymongo`` so that
filesystem-only deployments don't need the dependency. The actual MongoDB
calls are deferred until the first method invocation.

Connection
──────────
The connection is configured via env vars (read once on first use):

  MONGO_URI         e.g. ``mongodb://localhost:27017`` (default)
  MONGO_DB          database name; default ``pageindex``

Path → collection / document mapping
────────────────────────────────────
We treat each filesystem-style path as a key of the form
``"<bucket>:<id>"``. The simplest mapping that preserves all the existing
loaders is one collection (``"files"``) with documents keyed by the full
path. This means migration is purely a copy: every JSON file becomes a doc
of the form ``{"_id": "<path>", "data": <parsed JSON>}``.

This is intentionally crude — it lets you flip the backend on without
touching any extractor / loader code. A future iteration can split into
typed collections (``pages``, ``trees``, ``tables``, ``images``, ...) and
restructure path → query.

Usage
─────
    set STORAGE_BACKEND=mongodb
    set MONGO_URI=mongodb://localhost:27017
    python migrate_to_mongo.py --src corpus
    python query.py --corpus-dir corpus --query "..."

See ``migrate_to_mongo.py`` for the bulk-copy tool.
"""

from __future__ import annotations

import fnmatch
import os
import posixpath
from typing import Any


_COLLECTION = "files"
_DEFAULT_URI = "mongodb://localhost:27017"
_DEFAULT_DB  = "pageindex"


def _normalise_path(path: str) -> str:
    """Convert OS-specific separators into a POSIX-style key."""
    return path.replace("\\", "/").lstrip("./")


class MongoStorage:
    """Drop-in ``Storage`` backend that stores JSON blobs as Mongo documents."""

    def __init__(
        self,
        uri: str | None = None,
        db_name: str | None = None,
        collection: str = _COLLECTION,
    ) -> None:
        self._uri        = uri or os.environ.get("MONGO_URI", _DEFAULT_URI)
        self._db_name    = db_name or os.environ.get("MONGO_DB", _DEFAULT_DB)
        self._collection_name = collection
        self._client = None
        self._coll   = None

    # ── Lazy connection (so the import never fails when pymongo is absent) ──

    def _ensure_conn(self):
        if self._coll is not None:
            return self._coll
        try:
            from pymongo import MongoClient  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "MongoStorage requires `pymongo`. Install it with: "
                "pip install pymongo"
            ) from exc
        self._client = MongoClient(self._uri, serverSelectionTimeoutMS=3000)
        # Eager ping: surface connection errors *now*, not later.
        self._client.admin.command("ping")
        self._coll = self._client[self._db_name][self._collection_name]
        # Index on _id is automatic; nothing else needed.
        return self._coll

    # ── Storage protocol ─────────────────────────────────────────────────────

    def exists(self, path: str) -> bool:
        coll = self._ensure_conn()
        return coll.count_documents({"_id": _normalise_path(path)}, limit=1) > 0

    def read_json(self, path: str) -> dict[str, Any]:
        coll = self._ensure_conn()
        doc = coll.find_one({"_id": _normalise_path(path)})
        if doc is None:
            raise FileNotFoundError(path)
        return doc.get("data") or {}

    def write_json(self, path: str, data: dict[str, Any]) -> str:
        coll = self._ensure_conn()
        key = _normalise_path(path)
        coll.replace_one({"_id": key}, {"_id": key, "data": data}, upsert=True)
        return path

    def delete_prefix(self, directory: str) -> int:
        """Delete every document whose ``_id`` starts with ``directory``.

        Used by the API's ``/end_session`` cleanup to drop everything stored
        under ``sessions/<sid>/corpus/``. Returns the deleted count so the
        caller can log it. Filesystem cleanup is still the caller's job —
        this only handles the Mongo half.
        """
        coll = self._ensure_conn()
        prefix = _normalise_path(directory).rstrip("/") + "/"
        # Server-side regex anchored to start, with ^ escaped via re.escape
        # would be safer; the only special chars we see in session paths are
        # ASCII hex (uuid4().hex), '/' and '_', so a literal prefix is fine.
        result = coll.delete_many({"_id": {"$regex": f"^{prefix}"}})
        return int(getattr(result, "deleted_count", 0) or 0)

    def list_files(self, directory: str, pattern: str = "*") -> list[str]:
        coll = self._ensure_conn()
        prefix = _normalise_path(directory).rstrip("/") + "/"
        # Server-side prefix filter; pattern matching done client-side because
        # Mongo regex on _id is awkward across special chars.
        cursor = coll.find({"_id": {"$regex": f"^{prefix}"}}, {"_id": 1})
        keys: list[str] = []
        for doc in cursor:
            key = doc["_id"]
            relative = key[len(prefix):]
            if "/" in relative:
                continue   # subdirectory entry — we only want this dir
            if fnmatch.fnmatch(relative, pattern):
                keys.append(key)
        keys.sort()
        return keys

    def __repr__(self) -> str:
        return f"MongoStorage(uri={self._uri!r}, db={self._db_name!r})"
