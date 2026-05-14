"""Mongo CRUD for the sector-aware KPI workflow collections.

Three collections — three lifecycle states
──────────────────────────────────────────
* ``kpis_pending``         — verified-quote rows awaiting review or
                              auto-promotion. Default landing zone for
                              rows produced by Pass B.
* ``kpis_published``       — rows the promotion gate (Step 9) has
                              auto-published OR a human reviewer has
                              approved. This is the user-facing source
                              of truth.
* ``extractions_rejected`` — rows that failed quote verification (Step 7)
                              or were explicitly rejected during review.
                              Kept for audit, never queried at runtime.

Why a separate module
─────────────────────
:mod:`lib.mongo_storage` is a generic key-value store: documents keyed
by filesystem path, value is the parsed JSON. The KPI workflow needs
typed collections with composite-key uniqueness (a re-run on the same
PDF must update the existing row, not duplicate it). Wedging that into
the generic K-V wrapper would conflate two unrelated concerns. This
module lives next to it, mirroring the lazy-pymongo pattern used by
:mod:`lib.companies` and :mod:`lib.kpi_templates`.

Unique-key strategy
───────────────────
The composite key is

    ( doc_id, kpi_canonical, year, page, source_type )

Two rows reporting the same KPI for the same period from the same
table cell collapse to a single document. The same KPI extracted via
prose AND via a table on the same page is kept as two rows so audits
can compare them.

Offline mode
────────────
The promotion logic (:mod:`kpi_engine.promote`) writes JSON files
unconditionally; the Mongo upsert is opt-in and lives behind a flag.
The store imports ``pymongo`` lazily so this module is safe to import
on systems without it.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from typing import Any, Iterable

from kpi_engine.models.kpi import KPIRow

# ── Defaults ─────────────────────────────────────────────────────────────────

_DEFAULT_DB = "pageindex"
_DEFAULT_PENDING = "kpis_pending"
_DEFAULT_PUBLISHED = "kpis_published"
_DEFAULT_REJECTED = "extractions_rejected"


def _row_id(row: KPIRow | dict[str, Any]) -> str:
    """Build the composite ``_id`` for ``row`` — see module docstring."""
    if isinstance(row, KPIRow):
        d: dict[str, Any] = asdict(row)
    else:
        d = dict(row)
    parts = (
        str(d.get("doc_id") or "doc"),
        str(d.get("kpi_canonical") or "x"),
        str(d.get("year") or "?"),
        str(d.get("page") or 0),
        str(d.get("source_type") or "?"),
    )
    return "::".join(parts)


# ── Store ────────────────────────────────────────────────────────────────────


class MongoKpiStore:
    """Thin typed wrapper for the three KPI collections."""

    def __init__(
        self,
        uri: str | None = None,
        db_name: str | None = None,
        *,
        pending: str = _DEFAULT_PENDING,
        published: str = _DEFAULT_PUBLISHED,
        rejected: str = _DEFAULT_REJECTED,
    ) -> None:
        self._uri = uri or os.environ.get("MONGO_URI", "mongodb://localhost:27017")
        self._db_name = db_name or os.environ.get("MONGO_DB", _DEFAULT_DB)
        self._pending_name = pending
        self._published_name = published
        self._rejected_name = rejected
        self._client = None
        self._db = None
        self._coll_pending = None
        self._coll_published = None
        self._coll_rejected = None

    # ── Lazy connection ──────────────────────────────────────────────────────

    def _ensure_conn(self):
        if self._db is not None:
            return
        try:
            from pymongo import MongoClient  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover — install path
            raise RuntimeError(
                "MongoKpiStore requires `pymongo`. Install it with: "
                "pip install pymongo"
            ) from exc
        self._client = MongoClient(self._uri, serverSelectionTimeoutMS=3000)
        self._client.admin.command("ping")
        self._db = self._client[self._db_name]
        self._coll_pending = self._db[self._pending_name]
        self._coll_published = self._db[self._published_name]
        self._coll_rejected = self._db[self._rejected_name]
        # Indexes — idempotent.
        for c in (self._coll_pending, self._coll_published, self._coll_rejected):
            c.create_index("doc_id")
            c.create_index([("doc_id", 1), ("kpi_canonical", 1), ("year", 1)])
        self._coll_published.create_index("review_status")

    # ── Upserts ──────────────────────────────────────────────────────────────

    def _upsert_into(self, coll, rows: Iterable[KPIRow]) -> int:
        n = 0
        for r in rows:
            doc = asdict(r)
            doc["_id"] = _row_id(r)
            coll.replace_one({"_id": doc["_id"]}, doc, upsert=True)
            n += 1
        return n

    def upsert_pending(self, rows: Iterable[KPIRow]) -> int:
        self._ensure_conn()
        return self._upsert_into(self._coll_pending, rows)

    def upsert_published(self, rows: Iterable[KPIRow]) -> int:
        self._ensure_conn()
        n = self._upsert_into(self._coll_published, rows)
        # Promoted rows come out of pending — clear their entry there
        # so the same row isn't queued for review again.
        for r in rows:
            self._coll_pending.delete_one({"_id": _row_id(r)})
        return n

    def upsert_rejected(self, rows: Iterable[KPIRow]) -> int:
        self._ensure_conn()
        return self._upsert_into(self._coll_rejected, rows)

    # ── Reads (used by review.py and the QA layer in step 10) ──────────────

    def find_pending(self, *, doc_id: str | None = None) -> list[dict[str, Any]]:
        self._ensure_conn()
        q: dict[str, Any] = {}
        if doc_id:
            q["doc_id"] = doc_id
        return list(self._coll_pending.find(q, {"_id": 0}))

    def find_published(
        self,
        *,
        doc_id: str | None = None,
        kpi_canonical: str | None = None,
        year: str | None = None,
    ) -> list[dict[str, Any]]:
        self._ensure_conn()
        q: dict[str, Any] = {}
        if doc_id:
            q["doc_id"] = doc_id
        if kpi_canonical:
            q["kpi_canonical"] = kpi_canonical
        if year:
            q["year"] = year
        return list(self._coll_published.find(q, {"_id": 0}))

    # ── Targeted moves (review CLI uses these) ─────────────────────────────

    def promote_one(self, row: KPIRow) -> bool:
        """Move a single row from pending → published.

        Used by the human-review CLI when a reviewer manually approves
        a row that didn't meet the auto-promotion gate.
        """
        self._ensure_conn()
        doc = asdict(row)
        doc["_id"] = _row_id(row)
        doc["review_status"] = "published"
        self._coll_published.replace_one({"_id": doc["_id"]}, doc, upsert=True)
        self._coll_pending.delete_one({"_id": doc["_id"]})
        return True

    def reject_one(self, row: KPIRow) -> bool:
        """Move a single row from pending → extractions_rejected."""
        self._ensure_conn()
        doc = asdict(row)
        doc["_id"] = _row_id(row)
        doc["review_status"] = "rejected"
        self._coll_rejected.replace_one({"_id": doc["_id"]}, doc, upsert=True)
        self._coll_pending.delete_one({"_id": doc["_id"]})
        return True
