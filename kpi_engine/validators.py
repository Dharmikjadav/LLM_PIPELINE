"""Validators — per-KPI sanity bounds and cross-KPI invariants.

What this module does
─────────────────────
After Step 7's quote verifier accepts a row, this module looks at the
*content* of the value: is the magnitude plausible for the KPI? Do
two related KPIs in the same period agree with each other?

Two layers
──────────
1. **Per-row validators**  (:func:`validate_row`)
   * R&D / revenue should be in (0, 30] %.
   * Total employees should be in [100, 500_000].
   * ARPOB should be in [1_000, 5_000_000].
   * Currency-typed KPIs (capex, revenue, EBITDA, PAT, geographic
     revenue rows) must be > 0.
   * Generic ``unit == "percent"`` rows must lie in (0, 100].

2. **Cross-row invariants**  (:func:`validate_cross`)
   * Within a (period, doc_id, is_consolidated) bucket:
       - ``Domestic share`` + ``Export share`` ≈ 100 (±1 pp).
       - ``ebitda``  ≤ ``revenue_total``.
       - ``pat``     ≤ ``ebitda``.
       - ``formulation_sales_<region>`` rows sum ≈
         ``formulation_sales_total`` (±5 % tolerance).

What this module does NOT do
────────────────────────────
Reject rows. Validators ONLY append entries to ``row.warnings`` — the
row's ``review_status`` is left untouched. Step 9's promotion gate is
the place where ``warnings != []`` blocks ``pending → published``.

This split exists because the quote verifier (Step 7) handles
*evidence* failures (the row can't be supported by the source) — those
are hard rejects. Validators handle *plausibility* failures (the value
might be wrong, but a human can adjudicate from the verified quote).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Iterable

from kpi_engine.models.kpi import KPIRow

# ── Helpers ─────────────────────────────────────────────────────────────────


def _add_warning(row: KPIRow, code: str) -> None:
    """Append ``code`` to ``row.warnings`` only if not already present."""
    if not code:
        return
    if code not in row.warnings:
        row.warnings.append(code)


def _is_currency_value(row: KPIRow) -> bool:
    """True for rows that report a currency magnitude rather than a percent
    or a count. Used by the generic positive-magnitude check."""
    return row.unit in {"inr", "usd", "eur", "gbp", "jpy", "INR_cr",
                        "INR_mn", "currency"}


# ── Per-KPI bounds ──────────────────────────────────────────────────────────


def _check_rnd_pct_revenue(row: KPIRow) -> None:
    if row.value is None:
        _add_warning(row, "rnd_pct_value_missing")
        return
    if not (0 < row.value <= 30):
        _add_warning(row, "rnd_pct_outside_band")


def _check_total_employees(row: KPIRow) -> None:
    if row.value is None:
        _add_warning(row, "employees_value_missing")
        return
    if not (100 <= row.value <= 500_000):
        _add_warning(row, "employees_outside_band")


def _check_arpob(row: KPIRow) -> None:
    if row.value is None:
        _add_warning(row, "arpob_value_missing")
        return
    # Indian hospitals: ~30 k–150 k INR/day. We allow a wider 1 k–5 M
    # band so paise / pre-conversion rows still pass with a warning
    # rather than blocking promotion at the value layer.
    if not (1_000 <= row.value <= 5_000_000):
        _add_warning(row, "arpob_outside_band")


def _check_currency_positive(row: KPIRow) -> None:
    """Rows whose unit denotes currency should report a positive number."""
    if not _is_currency_value(row):
        return
    if row.value is None:
        _add_warning(row, "currency_value_missing")
        return
    if row.value <= 0:
        _add_warning(row, "currency_value_non_positive")


def _check_percent_in_range(row: KPIRow) -> None:
    if row.unit != "percent":
        return
    if row.value is None:
        _add_warning(row, "percent_value_missing")
        return
    if not (0 < row.value <= 100):
        _add_warning(row, "percent_outside_band")


# Per-row registry — every kpi_canonical that has a specific bound
# registers here. Generic checks (``_check_currency_positive``,
# ``_check_percent_in_range``) run in addition for every row.
_KPI_VALIDATORS: dict[str, list[Callable[[KPIRow], None]]] = {
    "rnd_pct_revenue":   [_check_rnd_pct_revenue],
    "total_employees":   [_check_total_employees],
    "arpob":             [_check_arpob],
}

_GENERIC_VALIDATORS: list[Callable[[KPIRow], None]] = [
    _check_currency_positive,
    _check_percent_in_range,
]


def validate_row(row: KPIRow) -> KPIRow:
    """Run every applicable per-row validator. Mutates ``row.warnings``."""
    for fn in _KPI_VALIDATORS.get(row.kpi_canonical, []):
        fn(row)
    for fn in _GENERIC_VALIDATORS:
        fn(row)
    return row


# ── Cross-KPI invariants ────────────────────────────────────────────────────


def _bucket_key(row: KPIRow) -> tuple[str, str | None, bool | None]:
    """Group rows by ``(doc_id, year, is_consolidated)``."""
    return (row.doc_id, row.year, row.is_consolidated)


def _check_domestic_export_sum_to_100(rows: list[KPIRow]) -> None:
    """When both Domestic share and Export share exist for the same
    (doc, period, view), their values must add to ~100."""
    pair: dict[tuple, dict[str, KPIRow]] = defaultdict(dict)
    for row in rows:
        if row.kpi_canonical != "domestic_export_revenue_pct":
            continue
        if row.value is None:
            continue
        if row.kpi_name == "Domestic share":
            pair[_bucket_key(row)]["domestic"] = row
        elif row.kpi_name == "Export share":
            pair[_bucket_key(row)]["export"] = row
    for bucket, half in pair.items():
        d = half.get("domestic")
        e = half.get("export")
        if d is None or e is None:
            continue
        total = (d.value or 0) + (e.value or 0)
        if abs(total - 100.0) > 1.0:
            _add_warning(d, "domestic_export_sum_off_100")
            _add_warning(e, "domestic_export_sum_off_100")


def _check_ebitda_le_revenue(rows: list[KPIRow]) -> None:
    """``ebitda`` should not exceed ``revenue_total`` for the same period."""
    by_bucket: dict[tuple, dict[str, KPIRow]] = defaultdict(dict)
    for row in rows:
        if row.kpi_canonical not in ("ebitda", "revenue_total"):
            continue
        if row.value is None:
            continue
        # Only one row per kpi per bucket — pick the highest-confidence
        # one (rule rows beat LLM rows; later occurrences within the
        # same path keep the larger magnitude).
        prev = by_bucket[_bucket_key(row)].get(row.kpi_canonical)
        if prev is None or _prefer(prev, row):
            by_bucket[_bucket_key(row)][row.kpi_canonical] = row
    for bucket, kpis in by_bucket.items():
        e = kpis.get("ebitda")
        r = kpis.get("revenue_total")
        if e is None or r is None:
            continue
        if (e.value or 0) > (r.value or 0):
            _add_warning(e, "ebitda_exceeds_revenue")


def _check_pat_le_ebitda(rows: list[KPIRow]) -> None:
    """``pat`` should not exceed ``ebitda`` for the same period."""
    by_bucket: dict[tuple, dict[str, KPIRow]] = defaultdict(dict)
    for row in rows:
        if row.kpi_canonical not in ("pat", "ebitda"):
            continue
        if row.value is None:
            continue
        prev = by_bucket[_bucket_key(row)].get(row.kpi_canonical)
        if prev is None or _prefer(prev, row):
            by_bucket[_bucket_key(row)][row.kpi_canonical] = row
    for bucket, kpis in by_bucket.items():
        p = kpis.get("pat")
        e = kpis.get("ebitda")
        if p is None or e is None:
            continue
        if (p.value or 0) > (e.value or 0):
            _add_warning(p, "pat_exceeds_ebitda")


def _check_geo_sum_matches_total(rows: list[KPIRow]) -> None:
    """``formulation_sales_<region>`` rows should sum to
    ``formulation_sales_total`` for the same period — within ±5 %.

    Only fires when the total exists AND every region row in the
    bucket exists. Partial buckets are silent (different reports
    publish different breakdowns)."""
    by_bucket: dict[tuple, dict[str, KPIRow]] = defaultdict(dict)
    for row in rows:
        k = row.kpi_canonical
        if not k.startswith("formulation_sales_"):
            continue
        if row.value is None:
            continue
        prev = by_bucket[_bucket_key(row)].get(k)
        if prev is None or _prefer(prev, row):
            by_bucket[_bucket_key(row)][k] = row
    for bucket, kpis in by_bucket.items():
        total_row = kpis.get("formulation_sales_total")
        if total_row is None:
            continue
        region_keys = [
            "formulation_sales_domestic",
            "formulation_sales_us",
            "formulation_sales_emerging_markets",
            "formulation_sales_rest_of_world",
        ]
        regions = [kpis[k] for k in region_keys if k in kpis]
        if len(regions) < 2:
            continue   # not enough regions to draw a conclusion
        region_sum = sum(r.value or 0 for r in regions)
        total = total_row.value or 0
        if total <= 0:
            continue
        # ±5 % tolerance — Indian ARs round each region to one decimal.
        if abs(region_sum - total) / total > 0.05:
            _add_warning(total_row, "geo_sum_does_not_match_total")
            for r in regions:
                _add_warning(r, "geo_sum_does_not_match_total")


def _prefer(prev: KPIRow, candidate: KPIRow) -> bool:
    """Return True if ``candidate`` should replace ``prev`` in a bucket.

    Tie-break order:
      1. Higher confidence wins.
      2. Same confidence — prefer rule path over llm.
      3. Same path — prefer table source over prose.
      4. Anything else — keep the existing.
    """
    if (candidate.confidence or 0) > (prev.confidence or 0):
        return True
    if (candidate.confidence or 0) < (prev.confidence or 0):
        return False
    rank = {"rule": 2, "": 1, "llm": 0}
    if rank.get(candidate.path, 0) > rank.get(prev.path, 0):
        return True
    if rank.get(candidate.path, 0) < rank.get(prev.path, 0):
        return False
    src_rank = {"table": 2, "computed": 1, "prose": 0, "llm": 0}
    return src_rank.get(candidate.source_type, 0) > src_rank.get(prev.source_type, 0)


_CROSS_VALIDATORS: list[Callable[[list[KPIRow]], None]] = [
    _check_domestic_export_sum_to_100,
    _check_ebitda_le_revenue,
    _check_pat_le_ebitda,
    _check_geo_sum_matches_total,
]


def validate_cross(rows: list[KPIRow]) -> list[KPIRow]:
    """Run every cross-row invariant. Mutates ``row.warnings`` in place
    on the rows that the invariant applies to. Returns the same list
    so callers can chain."""
    for fn in _CROSS_VALIDATORS:
        try:
            fn(rows)
        except Exception:  # noqa: BLE001 — never crash the runner
            continue
    return rows


# ── Top-level driver ────────────────────────────────────────────────────────


def validate_rows(rows: Iterable[KPIRow]) -> list[KPIRow]:
    """Run per-row validators then cross-row invariants. Idempotent —
    ``warnings`` deduplicates internally."""
    materialised = list(rows)
    for r in materialised:
        validate_row(r)
    validate_cross(materialised)
    return materialised
