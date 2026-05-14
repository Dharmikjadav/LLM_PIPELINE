"""Sector-aware KPI lookup processor (Step 10).

Given a :class:`query_engine.models.query_intent.QueryIntent` whose
``intent == "kpi_lookup"``, this module looks up the matching row(s)
in ``kpis_published.json`` (or, when ``--mongo`` is in use, the
``kpis_published`` collection) and returns a :class:`qa_engine.models.qa_response.KPIResponse`.

No LLM is called on this path. The published store IS the source of
truth — we already validated the value, verified the quote, and
promoted it. Re-running the LLM would only re-introduce risk.

Lookup key
──────────
A row matches when:

    * ``kpi_canonical`` equals the intent's ``kpi_lookup.kpi_canonical``.
    * ``year`` equals the intent's ``kpi_lookup.period.canonical``
      (when a period was detected) — otherwise every period is
      returned and ranked by recency.
    * ``doc_id``, when supplied, matches as well (for corpus mode).

When more than one row matches we prefer (in order):
    1. Exact period match.
    2. Highest confidence.
    3. ``path == "rule"`` over LLM.
    4. ``source_type == "table"`` over prose / computed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from qa_engine.models.qa_response import KPIResponse, SourceReference

# ── Defaults ────────────────────────────────────────────────────────────────

_DEFAULT_PUBLISHED_PATH = "kpi_engine/output/json/kpis_published.json"


# ── Loaders ─────────────────────────────────────────────────────────────────


def _load_published_from_json(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read ``kpis_published.json``. Returns an empty list when absent."""
    p = Path(path)
    if not p.is_file():
        return []
    try:
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:  # noqa: BLE001
        return []
    if not isinstance(data, list):
        return []
    return [r for r in data if isinstance(r, dict)]


def _load_published_from_mongo(
    *,
    doc_id: str | None,
    kpi_canonical: str,
    year: str | None,
    mongo_uri: str | None,
    mongo_db: str | None,
) -> list[dict[str, Any]]:
    from lib.kpi_storage import MongoKpiStore  # noqa: PLC0415
    store = MongoKpiStore(uri=mongo_uri, db_name=mongo_db)
    return store.find_published(
        doc_id=doc_id, kpi_canonical=kpi_canonical, year=year,
    )


# ── Match + ranking ─────────────────────────────────────────────────────────


def _filter_rows(
    rows: list[dict[str, Any]],
    *,
    kpi_canonical: str,
    period_canonical: str | None,
    doc_id: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(exact_period_matches, period_agnostic_matches)``."""
    exact: list[dict[str, Any]] = []
    period_agnostic: list[dict[str, Any]] = []
    for r in rows:
        if r.get("kpi_canonical") != kpi_canonical:
            continue
        if doc_id and r.get("doc_id") and r.get("doc_id") != doc_id:
            continue
        if period_canonical and r.get("year") == period_canonical:
            exact.append(r)
        else:
            period_agnostic.append(r)
    return exact, period_agnostic


def _rank(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort matched rows so the strongest evidence is first."""
    path_rank = {"rule": 2, "": 1, "llm": 0}
    source_rank = {"table": 3, "computed": 2, "prose": 1, "llm": 0}

    def key(r: dict[str, Any]) -> tuple[float, int, int, str]:
        return (
            -float(r.get("confidence") or 0),
            -path_rank.get(str(r.get("path") or ""), 0),
            -source_rank.get(str(r.get("source_type") or ""), 0),
            str(r.get("year") or ""),
        )

    return sorted(rows, key=key)


# ── Public API ──────────────────────────────────────────────────────────────


def answer_kpi_lookup(
    *,
    query: str,
    intent: dict[str, Any],
    doc_id: str | None = None,
    published_path: str | os.PathLike[str] = _DEFAULT_PUBLISHED_PATH,
    use_mongo: bool = False,
    mongo_uri: str | None = None,
    mongo_db: str | None = None,
) -> KPIResponse:
    """Resolve a ``kpi_lookup`` intent to a :class:`KPIResponse`.

    Args:
        query:           The original user query (echoed in the response).
        intent:          ``QueryIntent.to_dict()``. The
                         ``metadata.kpi_lookup`` block (set by the router
                         in :mod:`query_engine.engine`) carries
                         ``kpi_canonical`` and an optional ``period``.
        doc_id:          When set, restricts matching to one document
                         (corpus mode).
        published_path:  Path to ``kpis_published.json``.
        use_mongo:       If True, query the Mongo collection instead of
                         the file. The two stores are not mixed.
    """
    meta = (intent or {}).get("metadata", {}).get("kpi_lookup") or {}
    kpi_canonical = str(meta.get("kpi_canonical") or "").strip()
    kpi_label = str(meta.get("kpi_label") or kpi_canonical or "")
    period_obj = meta.get("period")
    period_canonical = (
        period_obj.get("canonical")
        if isinstance(period_obj, dict)
        else None
    )

    if not kpi_canonical:
        return KPIResponse(
            query=query,
            kpi_canonical="",
            kpi_label="",
            period=period_canonical,
            confidence=0.0,
            not_found=True,
            metadata={"reason": "missing_kpi_canonical_in_intent"},
        )

    # ── Source: Mongo or JSON ─────────────────────────────────────────────
    if use_mongo:
        try:
            rows = _load_published_from_mongo(
                doc_id=doc_id,
                kpi_canonical=kpi_canonical,
                year=period_canonical,
                mongo_uri=mongo_uri,
                mongo_db=mongo_db,
            )
            source_label = "mongo"
        except Exception as exc:  # noqa: BLE001
            return KPIResponse(
                query=query,
                kpi_canonical=kpi_canonical,
                kpi_label=kpi_label,
                period=period_canonical,
                confidence=0.0,
                not_found=True,
                metadata={"reason": "mongo_lookup_failed", "error": str(exc)},
            )
    else:
        rows = _load_published_from_json(published_path)
        source_label = str(published_path)

    # ── Filter + rank ────────────────────────────────────────────────────
    exact, agnostic = _filter_rows(
        rows,
        kpi_canonical=kpi_canonical,
        period_canonical=period_canonical,
        doc_id=doc_id,
    )
    if exact:
        ranked = _rank(exact)
        match_kind = "exact_period"
    elif period_canonical is None and agnostic:
        # No period requested → return all rows ranked by recency
        # (the year string sorts naturally).
        ranked = _rank(agnostic)
        match_kind = "no_period_requested"
    else:
        # Period requested but no exact match → fall back to the most
        # recent published row for the same KPI, with a flag the caller
        # can surface.
        ranked = _rank(agnostic)
        match_kind = "fallback_other_period" if ranked else "no_match"

    if not ranked:
        return KPIResponse(
            query=query,
            kpi_canonical=kpi_canonical,
            kpi_label=kpi_label,
            period=period_canonical,
            confidence=0.0,
            not_found=True,
            metadata={
                "reason": "no_published_row",
                "lookup_source": source_label,
                "doc_id": doc_id,
            },
        )

    # ── Build sources ────────────────────────────────────────────────────
    sources = [
        SourceReference(
            page=int(r.get("page") or 0),
            section=str(r.get("section") or ""),
            element=("Table" if r.get("source_type") == "table"
                     else "Text" if r.get("source_type") == "prose"
                     else "KPI"),
            quote=str(r.get("exact_quote") or r.get("context") or ""),
        )
        for r in ranked
    ]

    confidence = min(float(r.get("confidence") or 0) for r in ranked)
    return KPIResponse(
        query=query,
        kpi_canonical=kpi_canonical,
        kpi_label=kpi_label,
        rows=ranked,
        period=period_canonical,
        sources=sources,
        confidence=confidence,
        not_found=False,
        metadata={
            "match_kind":     match_kind,
            "lookup_source":  source_label,
            "doc_id":         doc_id,
            "row_count":      len(ranked),
        },
    )
