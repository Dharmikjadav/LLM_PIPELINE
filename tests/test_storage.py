"""Tests for ``lib.storage`` — the filesystem-vs-MongoDB seam."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from lib.storage import FilesystemStorage, _select_backend, get_default_storage


def test_filesystem_round_trip(tmp_path: Path):
    fs = FilesystemStorage()
    p = str(tmp_path / "sub" / "thing.json")
    fs.write_json(p, {"x": 1, "y": [2, 3]})
    assert fs.exists(p) is True
    assert fs.read_json(p) == {"x": 1, "y": [2, 3]}


def test_filesystem_list_files(tmp_path: Path):
    fs = FilesystemStorage()
    for i in range(3):
        (tmp_path / f"page_{i:03d}.json").write_text("{}")
    (tmp_path / "other.txt").write_text("ignore me")

    json_files = fs.list_files(str(tmp_path), "page_*.json")
    assert len(json_files) == 3
    assert all(f.endswith(".json") for f in json_files)


def test_filesystem_exists_false_when_missing():
    fs = FilesystemStorage()
    assert fs.exists("/definitely/does/not/exist.json") is False


def test_select_backend_filesystem():
    assert isinstance(_select_backend("filesystem"), FilesystemStorage)
    assert isinstance(_select_backend("fs"), FilesystemStorage)
    assert isinstance(_select_backend(""), FilesystemStorage)


def test_select_backend_unknown_raises():
    with pytest.raises(ValueError):
        _select_backend("nonsense_backend")


def test_default_storage_is_filesystem_unless_env_set(monkeypatch):
    monkeypatch.delenv("STORAGE_BACKEND", raising=False)
    assert isinstance(get_default_storage(), FilesystemStorage)


def test_select_backend_mongodb_raises_when_module_missing(monkeypatch):
    """When ``mongodb`` is requested but lib.mongo_storage is unavailable,
    a clear RuntimeError must be raised — not a confusing ImportError."""
    # Hide lib.mongo_storage from import.
    import sys
    monkeypatch.setitem(sys.modules, "lib.mongo_storage", None)
    with pytest.raises(RuntimeError, match="STORAGE_BACKEND=mongodb requested"):
        _select_backend("mongodb")


def test_mongo_storage_importable_without_pymongo():
    """The module must import cleanly even if pymongo isn't installed —
    only when a method is *called* should the missing-pymongo error fire."""
    from lib.mongo_storage import MongoStorage, _normalise_path
    # Constructor must not connect.
    store = MongoStorage(uri="mongodb://nowhere:27017", db_name="test")
    # Path normalisation is pure logic.
    assert _normalise_path("a\\b\\c.json") == "a/b/c.json"
    assert _normalise_path("./a/b.json") == "a/b.json"


def test_select_backend_mongodb_returns_class_when_module_present():
    """Verifying the import path actually wires up to MongoStorage."""
    from lib.mongo_storage import MongoStorage
    backend = _select_backend("mongodb")
    assert isinstance(backend, MongoStorage)
