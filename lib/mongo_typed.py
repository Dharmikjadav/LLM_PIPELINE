"""
Typed MongoDB writers / readers — coexist with the legacy ``files`` blob.

Why
───
``lib/mongo_storage.py`` migrates the filesystem to Mongo as ``{_id, data}``
blobs. That works for path-keyed reads but cannot answer cross-document
queries like *"every doc with FY24 EPS > 10, ranked by value"* without
an index on the metric.

This module writes the same KPI / page / table / vision / tree / meta
data into per-domain collections (declared in ``lib/mongo_indexes.py``)
so those queries become single-pipeline aggregations. Both stores can
run side by side: callers pass ``mongo_uri`` / ``mongo_db`` to opt in.

GridFS
──────
Vision-engine outputs occasionally embed base64-encoded page renders
(>1 MB). Mongo's 16 MB per-document cap is generous, but storing them
inline blows up backup size. ``upsert_vision`` detects
``payload["image_b64"]`` over ``GRIDFS_THRESHOLD_BYTES`` and offloads
to GridFS, replacing the inline blob with ``{"gridfs_id": ObjectId(...)}``.
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Iterable

from lib.mongo_indexes import (
    COLL_DOC_META,
    COLL_KPIS,
    COLL_PAGES,
    COLL_TABLES,
    COLL_TREES,
    COLL_VISION,
    ensure_indexes,
)

# Inline payloads larger than this are offloaded to GridFS. 1 MB is well
# below Mongo's 16 MB document cap but high enough that small chart
# summaries (~2-30 KB) and most vision JSONs stay inline for fast reads.
GRIDFS_THRESHOLD_BYTES = 1 * 1024 * 1024

# Bulk-write batch size. Pymongo flushes in batches anyway, but keeping
# our chunk size bounded means a single 10k-row KPI dump doesn't
# allocate a giant in-memory list of UpdateOne ops.
BULK_BATCH_SIZE = 500


# ── Connection helpers ──────────────────────────────────────────────────────

def get_db(uri: str | None = None, db_name: str | None = None):
    """Return a connected ``pymongo`` database, eagerly pinged.

    Defaults pull from ``MONGO_URI`` and ``MONGO_DB`` env vars (matching
    the conventions in ``lib/mongo_storage.py``). Importing pymongo is
    deferred so file-only deployments don't need the dependency.
    """
    try:
        from pymongo import MongoClient  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "lib/mongo_typed requires `pymongo`. Install with: pip install pymongo"
        ) from exc

    uri = uri or os.environ.get("MONGO_URI", "mongodb://localhost:27017")
    db_name = db_name or os.environ.get("MONGO_DB", "pageindex")
    client = MongoClient(uri, serverSelectionTimeoutMS=3000)
    client.admin.command("ping")  # eager fail
    return client[db_name]


# ── Bulk helpers ────────────────────────────────────────────────────────────

def _bulk_upsert(coll, docs: list[dict[str, Any]], key_fields: list[str]) -> int:
    """Idempotent bulk-upsert. Returns count attempted."""
    if not docs:
        return 0
    try:
        from pymongo import ReplaceOne  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("pymongo required for bulk upserts") from exc

    ops: list[Any] = []
    for d in docs:
        flt = {k: d[k] for k in key_fields if k in d}
        if not flt:
            warnings.warn(f"[mongo_typed] doc missing key fields {key_fields!r}, "
                          f"skipping: {d}")
            continue
        ops.append(ReplaceOne(flt, d, upsert=True))
        if len(ops) >= BULK_BATCH_SIZE:
            coll.bulk_write(ops, ordered=False)
            ops = []
    if ops:
        coll.bulk_write(ops, ordered=False)
    return len(docs)


# ── Per-domain writers ──────────────────────────────────────────────────────

def upsert_kpis(db, doc_id: str, rows: list[dict[str, Any]]) -> int:
    """Insert/replace KPI rows. ``rows`` are ``KPIRow.to_dict()`` outputs.

    Composite ``_id`` keeps each (page, canonical, year, quarter, value)
    a unique row even before the heuristic dedupe runs, so the typed
    collection mirrors the on-disk ``all_kpis.json`` shape.
    """
    if not rows:
        return 0
    coll = db[COLL_KPIS]
    enriched: list[dict[str, Any]] = []
    for r in rows:
        # Composite _id: stable across re-runs so re-extraction overwrites
        # rather than duplicating.
        _id = (
            f"{doc_id}:{r.get('page', 0)}:{r.get('kpi_canonical', '?')}:"
            f"{r.get('year') or ''}:{r.get('period_quarter') or 0}:"
            f"{round(r.get('value') or 0, 4)}"
        )
        d = dict(r)
        d["_id"] = _id
        d.setdefault("doc_id", doc_id)
        enriched.append(d)
    return _bulk_upsert(coll, enriched, key_fields=["_id"])


def upsert_pages(db, doc_id: str, pages: Iterable[dict[str, Any]]) -> int:
    """Insert/replace pdf_parser page outputs."""
    coll = db[COLL_PAGES]
    docs: list[dict[str, Any]] = []
    for p in pages:
        page_num = int(p.get("page_number") or 0)
        if page_num <= 0:
            continue
        docs.append({
            "_id":         f"{doc_id}:{page_num:05d}",
            "doc_id":      doc_id,
            "page":        page_num,
            "raw_text":    p.get("raw_text") or p.get("text") or "",
            "headings":    p.get("headings", []),
            "tables":      p.get("tables", []),
            "images":      p.get("images", []),
            "metadata":    p.get("metadata", {}),
        })
    return _bulk_upsert(coll, docs, key_fields=["_id"])


def upsert_tables(db, doc_id: str, tables: Iterable[dict[str, Any]]) -> int:
    """Insert/replace table_engine table outputs."""
    coll = db[COLL_TABLES]
    docs: list[dict[str, Any]] = []
    for t in tables:
        page = int(t.get("page_number") or 0)
        table_id = t.get("table_id") or f"{page:03d}_{len(docs):03d}"
        if page <= 0:
            continue
        d = dict(t)
        d["_id"]    = f"{doc_id}:{table_id}"
        d["doc_id"] = doc_id
        d["page"]   = page
        d["table_id"] = table_id
        docs.append(d)
    return _bulk_upsert(coll, docs, key_fields=["_id"])


def _maybe_offload_to_gridfs(db, payload: dict[str, Any]) -> dict[str, Any]:
    """If ``payload["image_b64"]`` is too large, push to GridFS and rewrite."""
    blob = payload.get("image_b64") or payload.get("image_data")
    if not blob or not isinstance(blob, str):
        return payload
    # base64 length is ~4/3 of raw bytes — cheap pre-check.
    if len(blob) < GRIDFS_THRESHOLD_BYTES:
        return payload
    try:
        from gridfs import GridFS  # noqa: PLC0415
    except ImportError:
        warnings.warn("[mongo_typed] gridfs not installed; storing inline")
        return payload
    fs = GridFS(db)
    # Strip whitespace and base64-decode for storage (saves ~25%).
    import base64  # noqa: PLC0415
    try:
        raw = base64.b64decode(blob)
    except Exception:
        # Not actually base64 — store as-is.
        raw = blob.encode("utf-8")
    file_id = fs.put(raw, filename=payload.get("image_id", "image"))
    out = dict(payload)
    out.pop("image_b64", None)
    out.pop("image_data", None)
    out["gridfs_id"] = file_id
    out["gridfs_size"] = len(raw)
    return out


def upsert_vision(db, doc_id: str, images: Iterable[dict[str, Any]]) -> int:
    """Insert/replace vision_engine image-analysis outputs.

    Large inline base64 blobs are offloaded to GridFS automatically —
    see ``GRIDFS_THRESHOLD_BYTES``. The remaining JSON keeps a
    ``gridfs_id`` reference so readers can reconstitute on demand.
    """
    coll = db[COLL_VISION]
    docs: list[dict[str, Any]] = []
    for img in images:
        page = int(img.get("page_number") or 0)
        image_id = img.get("image_id") or f"{page:03d}_{len(docs):03d}"
        if page <= 0:
            continue
        d = _maybe_offload_to_gridfs(db, dict(img))
        d["_id"]      = f"{doc_id}:{image_id}"
        d["doc_id"]   = doc_id
        d["page"]     = page
        d["image_id"] = image_id
        docs.append(d)
    return _bulk_upsert(coll, docs, key_fields=["_id"])


def upsert_tree(db, doc_id: str, tree_payload: dict[str, Any]) -> None:
    """Replace the whole tree_index for ``doc_id`` (one doc per docID)."""
    coll = db[COLL_TREES]
    payload = dict(tree_payload)
    payload["_id"]    = doc_id
    payload["doc_id"] = doc_id
    coll.replace_one({"_id": doc_id}, payload, upsert=True)


def upsert_doc_meta(db, doc_id: str, meta: dict[str, Any]) -> None:
    """Replace the manifest entry for ``doc_id`` (title, total_pages, fingerprint)."""
    coll = db[COLL_DOC_META]
    payload = dict(meta)
    payload["_id"]    = doc_id
    payload["doc_id"] = doc_id
    coll.replace_one({"_id": doc_id}, payload, upsert=True)


# ── Read helpers ────────────────────────────────────────────────────────────

def find_kpis(
    db,
    *,
    doc_ids: list[str] | None = None,
    canonical: str | None = None,
    year: str | None = None,
    quarter: int | None = None,
    min_value: float | None = None,
    sort_by_value_desc: bool = False,
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Indexed query against the kpis collection. Returns plain dicts.

    Examples
    ────────
        # All FY24 EPS rows, ranked by value:
        find_kpis(db, canonical="eps", year="2024", sort_by_value_desc=True)

        # Every KPI extracted from sun_pharma_2024:
        find_kpis(db, doc_ids=["sun_pharma_2024"])
    """
    coll = db[COLL_KPIS]
    query: dict[str, Any] = {}
    if doc_ids:
        query["doc_id"] = {"$in": doc_ids}
    if canonical:
        query["kpi_canonical"] = canonical
    if year:
        query["year"] = year
    if quarter is not None:
        query["period_quarter"] = quarter
    if min_value is not None:
        query["value"] = {"$gte": min_value}

    cursor = coll.find(query)
    if sort_by_value_desc:
        cursor = cursor.sort("value", -1)
    if limit > 0:
        cursor = cursor.limit(limit)
    return list(cursor)


def get_tree(db, doc_id: str) -> dict[str, Any] | None:
    """Read the full tree_index payload for ``doc_id``."""
    return db[COLL_TREES].find_one({"_id": doc_id})


def get_doc_meta(db, doc_id: str) -> dict[str, Any] | None:
    """Read the manifest for ``doc_id``."""
    return db[COLL_DOC_META].find_one({"_id": doc_id})


# ── GridFS read helpers ─────────────────────────────────────────────────────

def fetch_gridfs_blob(db, file_id: Any, *, as_base64: bool = False) -> bytes | str | None:
    """Read a blob previously stored via ``_maybe_offload_to_gridfs``.

    Args:
        db:        pymongo database (same one passed to upsert_vision).
        file_id:   ``ObjectId`` from ``vision_doc["gridfs_id"]``.
        as_base64: when True, return a base64-encoded string (the same
                   form the inline ``image_b64`` field carried before
                   offload). When False, return raw bytes.

    Returns ``None`` if the file is missing.
    """
    try:
        from gridfs import GridFS  # noqa: PLC0415
        from gridfs.errors import NoFile  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "fetch_gridfs_blob requires `pymongo` (which bundles gridfs)."
        ) from exc
    fs = GridFS(db)
    try:
        raw = fs.get(file_id).read()
    except NoFile:
        return None
    if as_base64:
        import base64  # noqa: PLC0415
        return base64.b64encode(raw).decode("ascii")
    return raw


def hydrate_vision_blob(db, vision_doc: dict[str, Any]) -> dict[str, Any]:
    """Re-inline the ``image_b64`` field of a vision row read from Mongo.

    When ``upsert_vision`` offloaded an oversized blob to GridFS, the
    vision document contains ``gridfs_id`` instead of the raw bytes.
    Callers that need the bytes (e.g. re-running a chart through the
    vision model) call this helper to put ``image_b64`` back in place.

    No-op when the doc never had a blob, or when it was small enough
    to stay inline.
    """
    fid = vision_doc.get("gridfs_id")
    if fid is None:
        return vision_doc
    b64 = fetch_gridfs_blob(db, fid, as_base64=True)
    if b64 is None:
        return vision_doc
    out = dict(vision_doc)
    out["image_b64"] = b64
    return out


def find_vision_for_page(
    db, doc_id: str, page: int, *, hydrate: bool = False,
) -> list[dict[str, Any]]:
    """Return every vision row for ``(doc_id, page)``.

    ``hydrate=True`` re-inlines GridFS-offloaded blobs so the dict
    matches the original on-disk shape.
    """
    docs = list(db[COLL_VISION].find({"doc_id": doc_id, "page": page}))
    if hydrate:
        docs = [hydrate_vision_blob(db, d) for d in docs]
    return docs


# ── Top-level convenience: ensure indexes once at start of write batch ──

def ensure_ready(db) -> None:
    """Create indexes (idempotent). Call once before bulk writes."""
    ensure_indexes(db, verbose=False)
