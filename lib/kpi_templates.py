"""KPI template registry for sector-aware extraction.

Mirrors :mod:`lib.companies` in shape: a JSON-first store backed by the
files in ``config/kpi_templates/``, plus an optional Mongo store used
by :file:`scripts/seed_kpi_templates.py` and online CRUD callers.

Sector mapping
──────────────
The sector slugs come from :file:`config/companies_seed.json` →
``_meta.sectors``. Each sector slug corresponds to a JSON file in
``config/kpi_templates/<slug>.json`` plus the always-loaded
``universal.json``::

    formulations          → pharma_formulations.json + universal.json
    api_bulk_drug         → pharma_api_bulk.json     + universal.json
    biotechnology         → pharma_biotech.json      + universal.json
    hospitals_healthcare  → hospitals_healthcare.json + universal.json
    nutraceuticals        → nutraceuticals.json      + universal.json
    medical_devices       → medical_devices.json     + universal.json
    ophthalmic            → ophthalmic.json          + universal.json
    animal_health         → animal_health.json       + universal.json
    ayurveda              → ayurveda.json            + universal.json

The ``non_pharma`` sector is intentionally not present — companies
flagged with that sector are skipped by the sector-aware extractor.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

# ── Defaults ─────────────────────────────────────────────────────────────────

_DEFAULT_TEMPLATES_DIR = (
    Path(__file__).resolve().parent.parent / "config" / "kpi_templates"
)
_DEFAULT_COLLECTION = "kpi_templates"

# Sector-slug → file-name mapping. The "universal" entry is always loaded
# in addition to the sector-specific file.
_SECTOR_FILES: dict[str, str] = {
    "universal":           "universal.json",
    "formulations":        "pharma_formulations.json",
    "api_bulk_drug":       "pharma_api_bulk.json",
    "biotechnology":       "pharma_biotech.json",
    "hospitals_healthcare": "hospitals_healthcare.json",
    "nutraceuticals":      "nutraceuticals.json",
    "medical_devices":     "medical_devices.json",
    "ophthalmic":          "ophthalmic.json",
    "animal_health":       "animal_health.json",
    "ayurveda":            "ayurveda.json",
}


# ── Data model ───────────────────────────────────────────────────────────────


@dataclass
class KpiTemplate:
    """One KPI definition.

    Attributes:
        kpi_key:    Stable slug. Globally unique within ``(sector, kpi_key)``;
                    universal KPIs share keys with sector-specific KPIs only
                    where that's intentional (e.g. ``rnd_pct_revenue``).
        sector:     Sector slug this KPI belongs to (``"universal"`` or one
                    of the nine biopharma sectors).
        label:      Human-readable label.
        unit:       Canonical unit token (``"INR_cr"``, ``"percent"``,
                    ``"count"``, ``"days"``, ``"kl"``, ``"tonnes"``,
                    ``"units_billion"``, ``"INR_per_day"``,
                    ``"INR_per_year"``, ``"units_per_year"``).
        dtype:      Python type hint (``"currency"`` | ``"percent"``
                    | ``"int"`` | ``"float"`` | ``"ratio"``).
        aliases:    Surface forms used by the discovery pass (Step 5).
        synonyms:   Looser matches; used for reranking, not gating.
        rule_hint:  Free-form note about the deterministic extraction
                    rule (Step 6 plugs into this).
        page_hint:  Section names where this KPI usually appears; used
                    by the discovery pass to bias which pages to scan.
    """

    kpi_key: str
    sector: str
    label: str
    unit: str
    dtype: str
    aliases: list[str] = field(default_factory=list)
    synonyms: list[str] = field(default_factory=list)
    rule_hint: str = ""
    page_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict[str, Any], *, sector: str) -> "KpiTemplate":
        return KpiTemplate(
            kpi_key=str(data["kpi_key"]),
            sector=sector,
            label=str(data.get("label", "")),
            unit=str(data.get("unit", "")),
            dtype=str(data.get("dtype", "")),
            aliases=list(data.get("aliases", [])),
            synonyms=list(data.get("synonyms", [])),
            rule_hint=str(data.get("rule_hint", "")),
            page_hint=str(data.get("page_hint", "")),
        )


# ── JSON store ───────────────────────────────────────────────────────────────


def known_sectors(*, include_universal: bool = False) -> list[str]:
    """Return the list of sector slugs with a template file."""
    out = [s for s in _SECTOR_FILES if s != "universal" or include_universal]
    return out


class JsonKpiTemplateStore:
    """Read-only KPI template registry backed by ``config/kpi_templates/``."""

    def __init__(self, templates_dir: str | os.PathLike[str] | None = None) -> None:
        self.dir = Path(templates_dir) if templates_dir else _DEFAULT_TEMPLATES_DIR
        self._cache: dict[str, list[KpiTemplate]] = {}

    def _load_one(self, sector: str) -> list[KpiTemplate]:
        if sector in self._cache:
            return self._cache[sector]
        fname = _SECTOR_FILES.get(sector)
        if fname is None:
            raise KeyError(f"Unknown sector slug: {sector!r}. "
                           f"Known: {sorted(_SECTOR_FILES)}")
        path = self.dir / fname
        with path.open("r", encoding="utf-8") as fh:
            doc = json.load(fh)
        kpis = [
            KpiTemplate.from_dict(k, sector=sector)
            for k in doc.get("kpis", [])
        ]
        self._cache[sector] = kpis
        return kpis

    def universal(self) -> list[KpiTemplate]:
        return self._load_one("universal")

    def for_sector(self, sector: str) -> list[KpiTemplate]:
        """Return universal + sector-specific KPIs for ``sector``.

        Universal KPIs come first in the returned list. When a sector
        re-defines a KPI key that universal already provides, the
        sector-specific definition wins (the universal one is dropped).
        """
        sector_kpis = self._load_one(sector)
        universal = self.universal()
        sector_keys = {k.kpi_key for k in sector_kpis}
        merged = [u for u in universal if u.kpi_key not in sector_keys]
        merged.extend(sector_kpis)
        return merged

    def all(self) -> list[KpiTemplate]:
        """Return every KPI across every sector (including universal).

        Useful for the seed script and for global reporting.
        """
        out: list[KpiTemplate] = []
        for sector in _SECTOR_FILES:
            out.extend(self._load_one(sector))
        return out


# ── Mongo store (lazy, optional) ─────────────────────────────────────────────


class MongoKpiTemplateStore:
    """Mongo-backed registry. ``pymongo`` is imported lazily."""

    def __init__(
        self,
        uri: str | None = None,
        db_name: str | None = None,
        collection: str = _DEFAULT_COLLECTION,
    ) -> None:
        self._uri = uri or os.environ.get("MONGO_URI", "mongodb://localhost:27017")
        self._db_name = db_name or os.environ.get("MONGO_DB", "pageindex")
        self._collection_name = collection
        self._coll = None

    def _ensure_conn(self):
        if self._coll is not None:
            return self._coll
        try:
            from pymongo import MongoClient  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover — install path
            raise RuntimeError(
                "MongoKpiTemplateStore requires `pymongo`. Install it with: "
                "pip install pymongo"
            ) from exc
        client = MongoClient(self._uri, serverSelectionTimeoutMS=3000)
        client.admin.command("ping")
        self._coll = client[self._db_name][self._collection_name]
        # (sector, kpi_key) is the primary unique index.
        self._coll.create_index([("sector", 1), ("kpi_key", 1)], unique=True)
        self._coll.create_index("aliases")
        return self._coll

    def upsert_many(self, templates: Iterable[KpiTemplate]) -> int:
        coll = self._ensure_conn()
        n = 0
        for t in templates:
            coll.replace_one(
                {"sector": t.sector, "kpi_key": t.kpi_key},
                {
                    "_id": f"{t.sector}::{t.kpi_key}",
                    **t.to_dict(),
                },
                upsert=True,
            )
            n += 1
        return n

    def for_sector(self, sector: str) -> list[KpiTemplate]:
        coll = self._ensure_conn()
        cursor = coll.find(
            {"sector": {"$in": [sector, "universal"]}},
            {"_id": 0},
        )
        rows = list(cursor)
        sector_keys = {r["kpi_key"] for r in rows if r["sector"] == sector}
        # Drop universals that are overridden by the sector.
        merged = [r for r in rows if r["sector"] == "universal"
                  and r["kpi_key"] not in sector_keys]
        merged.extend(r for r in rows if r["sector"] == sector)
        return [KpiTemplate.from_dict(r, sector=r["sector"]) for r in merged]
