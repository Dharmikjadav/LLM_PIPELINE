"""Company registry and classifier for sector-aware KPI extraction.

Two storage backends, one classifier
────────────────────────────────────
* :class:`JsonCompanyStore` — reads :file:`config/companies_seed.json`.
  Always available, no dependencies. This is the primary path for the
  offline pipeline; it works without Mongo running.
* :class:`MongoCompanyStore` — reads / writes the ``companies`` Mongo
  collection. Used by :file:`scripts/seed_companies.py` and by online
  CRUD callers. Falls back to a clear error when ``pymongo`` isn't
  installed; matches the lazy-import pattern of
  :mod:`lib.mongo_storage`.

Classifier
──────────
:func:`classify_company` scans the first few pages of an annual-report
text dump for the alias strings registered against each company. The
company with the highest match count wins; on a tie, the first match
in seed order wins. Returns ``None`` when no alias is found in the
sampled text.

Why JSON-first
──────────────
The rest of this project keeps Mongo dormant — JSON files on disk are
the canonical storage. Step 9 of the upgrade plan introduces typed
``kpis_pending`` / ``kpis_published`` collections; until then, the
``companies`` collection is just a mirror of the seed file. Bootstrap
once with ``scripts/seed_companies.py`` if you want server-side
queries; otherwise the in-process JSON path is enough.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

# ── Defaults ─────────────────────────────────────────────────────────────────

_DEFAULT_SEED = Path(__file__).resolve().parent.parent / "config" / "companies_seed.json"
_DEFAULT_COLLECTION = "companies"


# ── Data model ───────────────────────────────────────────────────────────────


@dataclass
class Company:
    """One row of the companies registry.

    Attributes:
        company_id:            Stable slug (``"sun_pharma"``).
        name:                  Legal name.
        sector:                One of the §6/§7 sector slugs
                               (``"formulations"``, ``"hospitals_healthcare"``,
                               ``"biotechnology"`` etc).
        subsector:             Free-form refinement (``"specialty_generics"``,
                               ``"biosimilars"``). Optional.
        fiscal_year_end_month: 1..12. Indian biopharma uses ``3`` (March).
        aliases:               Strings the classifier scans for.
    """

    company_id: str
    name: str
    sector: str
    subsector: str | None = None
    fiscal_year_end_month: int = 3
    aliases: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "Company":
        return Company(
            company_id=str(data["company_id"]),
            name=str(data["name"]),
            sector=str(data["sector"]),
            subsector=data.get("subsector"),
            fiscal_year_end_month=int(data.get("fiscal_year_end_month", 3)),
            aliases=list(data.get("aliases", [])),
        )


# ── JSON store ───────────────────────────────────────────────────────────────


class JsonCompanyStore:
    """Read-only company registry backed by a JSON file."""

    def __init__(self, seed_path: str | os.PathLike[str] | None = None) -> None:
        self.seed_path = Path(seed_path) if seed_path else _DEFAULT_SEED
        self._companies: list[Company] | None = None

    def all(self) -> list[Company]:
        if self._companies is None:
            with self.seed_path.open("r", encoding="utf-8") as fh:
                doc = json.load(fh)
            self._companies = [Company.from_dict(c) for c in doc.get("companies", [])]
        return self._companies

    def get(self, company_id: str) -> Company | None:
        for c in self.all():
            if c.company_id == company_id:
                return c
        return None


# ── Mongo store (lazy, optional) ─────────────────────────────────────────────


class MongoCompanyStore:
    """Companies collection in MongoDB. ``pymongo`` is imported lazily."""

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
                "MongoCompanyStore requires `pymongo`. Install it with: "
                "pip install pymongo"
            ) from exc
        client = MongoClient(self._uri, serverSelectionTimeoutMS=3000)
        client.admin.command("ping")
        self._coll = client[self._db_name][self._collection_name]
        # Useful indexes — idempotent.
        self._coll.create_index("company_id", unique=True)
        self._coll.create_index("aliases")
        return self._coll

    def upsert_many(self, companies: Iterable[Company]) -> int:
        coll = self._ensure_conn()
        n = 0
        for c in companies:
            coll.replace_one(
                {"company_id": c.company_id},
                {"_id": c.company_id, **c.to_dict()},
                upsert=True,
            )
            n += 1
        return n

    def all(self) -> list[Company]:
        coll = self._ensure_conn()
        return [Company.from_dict(d) for d in coll.find({}, {"_id": 0})]

    def get(self, company_id: str) -> Company | None:
        coll = self._ensure_conn()
        doc = coll.find_one({"company_id": company_id}, {"_id": 0})
        return Company.from_dict(doc) if doc else None


# ── Classifier ───────────────────────────────────────────────────────────────


def _normalise_for_match(s: str) -> str:
    """Lower-case + collapse whitespace. Punctuation is preserved so that
    ``Dr. Reddy's`` matches ``dr. reddy's`` but not ``dr reddys``."""
    return " ".join(s.lower().split())


def classify_company(
    text: str,
    companies: Iterable[Company] | None = None,
    *,
    seed_path: str | os.PathLike[str] | None = None,
) -> Company | None:
    """Scan ``text`` for company aliases and return the best match.

    Args:
        text:        Text dump from the first few pages of the report.
        companies:   Pre-loaded company list. When ``None``, loads from
                     ``seed_path`` via :class:`JsonCompanyStore`.
        seed_path:   Optional override for the seed JSON.

    Returns:
        The :class:`Company` with the highest alias-occurrence count,
        breaking ties by seed order. ``None`` when no alias appears.

    Note:
        The text and the aliases are both lower-cased. Aliases sort
        longest-first within each company so that ``"Sun Pharmaceutical
        Industries Limited"`` is preferred over the bare ``"Sun Pharma"``
        substring of itself, avoiding double-counting.
    """
    if not text:
        return None
    if companies is None:
        companies = JsonCompanyStore(seed_path).all()
    haystack = _normalise_for_match(text)

    best: tuple[int, int, Company] | None = None  # (count, -seed_idx, company)
    for seed_idx, c in enumerate(companies):
        # Sort aliases by length descending so the most specific match wins
        # and is removed from the haystack before shorter ones are counted.
        # Otherwise ``"Sun Pharma"`` inside ``"Sun Pharmaceutical Industries
        # Ltd"`` would be counted twice for the same physical mention.
        sorted_aliases = sorted(
            (a for a in c.aliases if a),
            key=lambda x: -len(x),
        )
        scratch = haystack
        count = 0
        for alias in sorted_aliases:
            needle = _normalise_for_match(alias)
            if not needle:
                continue
            occurrences = scratch.count(needle)
            if occurrences > 0:
                count += occurrences
                # Mask out the matched span so a shorter alias contained in
                # this one cannot re-count it.
                scratch = scratch.replace(needle, " " * len(needle))
        if count == 0:
            continue
        # Tie-break: earlier seed_idx wins (so use -seed_idx as secondary key
        # in a max comparison).
        candidate = (count, -seed_idx, c)
        if best is None or candidate > best:
            best = candidate

    return best[2] if best else None


def classify_company_from_pages(
    pages_dir: str | os.PathLike[str],
    *,
    sample_pages: int = 5,
    seed_path: str | os.PathLike[str] | None = None,
) -> Company | None:
    """Read the first ``sample_pages`` pages from ``pages_dir`` and classify.

    Args:
        pages_dir:    Output directory of :class:`pdf_parser.PDFParser`
                      (the parent of ``json/``).
        sample_pages: How many leading pages to scan. Cover, table-of-
                      contents, and the chairman's letter usually mention
                      the company name within the first 5 pages of an
                      Indian annual report.
        seed_path:    Optional override for the seed JSON.
    """
    json_dir = Path(pages_dir) / "json"
    if not json_dir.is_dir():
        return None
    chunks: list[str] = []
    for n in range(1, sample_pages + 1):
        page_file = json_dir / f"page_{n:03d}.json"
        if not page_file.is_file():
            continue
        try:
            with page_file.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            txt = str(data.get("raw_text") or "")
            if txt:
                chunks.append(txt)
        except Exception:  # noqa: BLE001 — best-effort, the pipeline must continue
            continue
    if not chunks:
        return None
    return classify_company("\n".join(chunks), seed_path=seed_path)
