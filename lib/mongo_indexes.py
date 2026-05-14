"""
Schema + indexes for typed MongoDB collections.

Why
───
``lib/mongo_storage.py`` is a generic ``{_id, data}`` blob store: cheap
to migrate to but useless for cross-document queries like *"find every
doc whose FY24 EPS > 10"* — the metric value lives nested inside the
``data`` field with no index.

This module declares the per-domain collections and indexes that
support those queries. Writers live in ``lib/mongo_typed.py``; this
file is purely declarative so the same constants can be imported by
the writers, by ``ensure_indexes`` (idempotent setup), and by external
tooling.

Coexistence
───────────
The legacy ``files`` collection from ``lib/mongo_storage.py`` keeps
working: file-based loaders use it, typed-collection-aware code uses
the collections below. Migration to typed collections is opt-in via
``run_pipeline.py --use-mongo`` (or directly through the KPI engine's
new kwargs).
"""

from __future__ import annotations

from typing import Any


# ── Collection names ────────────────────────────────────────────────────────

COLL_KPIS     = "kpis"        # one doc per (doc, page, canonical, year, quarter, value)
COLL_PAGES    = "pages"       # one doc per (doc, page)
COLL_TABLES   = "tables"      # one doc per (doc, page, table_idx)
COLL_VISION   = "vision"      # one doc per (doc, page, image_idx)
COLL_TREES    = "trees"       # one doc per doc_id (whole tree_index payload)
COLL_DOC_META = "doc_meta"    # one doc per doc_id (manifest / fingerprint / title)
COLL_FILES    = "files"       # legacy generic blob collection (lib/mongo_storage)


# ── Indexes ─────────────────────────────────────────────────────────────────
# Each entry is a (collection_name, list_of_index_specs). Each spec is a
# dict with ``keys`` (a list of (field, direction) tuples — direction is
# 1 for ASC, -1 for DESC, "text" for full-text) plus optional flags
# (``unique``, ``name``).

_INDEX_SPECS: list[tuple[str, list[dict[str, Any]]]] = [
    (COLL_KPIS, [
        # Cross-doc lookup: "every EPS row across the corpus, sorted by year".
        {"keys": [("kpi_canonical", 1), ("year", 1)]},
        # Per-doc lookup: "every KPI extracted from this doc".
        {"keys": [("doc_id", 1), ("kpi_canonical", 1)]},
        # Ranked queries: "top 10 docs by FY24 EPS".
        {"keys": [("year", 1), ("kpi_canonical", 1), ("value", -1)]},
        # Fast "what KPIs were on page N of doc X".
        {"keys": [("doc_id", 1), ("page", 1)]},
    ]),
    (COLL_PAGES, [
        {"keys": [("doc_id", 1), ("page", 1)], "unique": True},
    ]),
    (COLL_TABLES, [
        {"keys": [("doc_id", 1), ("page", 1)]},
        {"keys": [("doc_id", 1), ("table_id", 1)]},
    ]),
    (COLL_VISION, [
        {"keys": [("doc_id", 1), ("page", 1)]},
    ]),
    (COLL_TREES, [
        # _id is doc_id — primary index already covers single-doc lookup;
        # nothing else to add here.
    ]),
    (COLL_DOC_META, [
        # Full-text index on title for keyword-based document selection.
        {"keys": [("title", "text")], "name": "title_text"},
        {"keys": [("fingerprint", 1)]},
    ]),
]


def ensure_indexes(db: Any, *, verbose: bool = False) -> dict[str, int]:
    """Create every declared index, idempotently. Safe to call on every run.

    Args:
        db: A ``pymongo.database.Database`` instance.
        verbose: Print one line per collection with the count of indexes set up.

    Returns:
        ``{collection: indexes_created_or_existing}``.
    """
    counts: dict[str, int] = {}
    for coll_name, specs in _INDEX_SPECS:
        coll = db[coll_name]
        n = 0
        for spec in specs:
            kwargs: dict[str, Any] = {}
            if "unique" in spec:
                kwargs["unique"] = spec["unique"]
            if "name" in spec:
                kwargs["name"] = spec["name"]
            # ``create_index`` is idempotent — if an equivalent index exists,
            # pymongo returns the existing name without error.
            coll.create_index(spec["keys"], **kwargs)
            n += 1
        counts[coll_name] = n
        if verbose:
            print(f"[mongo_indexes] {coll_name}: ensured {n} index(es)")
    return counts
