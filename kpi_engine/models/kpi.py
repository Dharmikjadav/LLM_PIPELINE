"""KPIRow dataclass — the single output type of the KPI extractor.

The schema is documented in ``kpi_engine/README.md`` and matches the user
specification (extended with ``value`` for the numeric form and
``kpi_canonical`` for the catalog key).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class KPIRow:
    """One extracted KPI value, grounded to a page (and optionally a table)."""

    doc_id:        str
    page:          int
    kpi_name:      str             # human label as seen in the document
    kpi_canonical: str             # catalog key (e.g. "ebitda_margin")
    category:      str             # profitability|growth|operational|...
    value_raw:     str             # original string ("23%", "₹120 crore")
    value:         float | None    # numeric form after normalisation
    unit:          str             # percent|inr|usd|ratio|count|...
    currency:      str | None      # "INR" | "USD" | None
    source_type:   str             # table|prose|chart
    confidence:    float           # 0.0 – 1.0

    # Optional fields populated when available.
    year:     str | None = None    # "2024" | "FY24" | None
    section:  str | None = None    # e.g. "Regional Revenue"
    context:  str | None = None    # surrounding ±200 chars for prose, or row text
    table_id: str | None = None    # table_engine table_id (when source_type=="table")

    # Period precision — when the metric is reported quarterly the year
    # alone is ambiguous. ``period_quarter`` is 1-4 for Q1–Q4 (or None
    # for annual / undisclosed). Together (year, period_quarter) form a
    # unique time bucket; the dedupe key in engine.py uses both so
    # Q3 EPS and Q4 EPS in the same year stay distinct rows.
    period_quarter: int | None = None

    # Reporting basis. True when the source row / prose explicitly says
    # "consolidated" (or implicit by being on a consolidated-results
    # page); False when "standalone" / "unconsolidated"; None when not
    # disclosed. Consolidated rows are preferred on dedupe ties so
    # cross-document comparison defaults to the apples-to-apples view.
    is_consolidated: bool | None = None

    # ── Sector-aware extraction (Step 7+) ────────────────────────────────
    # Verbatim slice of the source page text that justifies this row.
    # The Step 7 quote_verifier asserts ``exact_quote in source_page_text``
    # after whitespace + casing normalisation. Rule-path rows fill this
    # from the rule's ``context``; LLM-path rows fill it from the model
    # output (which is then verified before the row is kept). Empty
    # string means "no quote available" — promotion is gated.
    exact_quote: str = ""
    # Which extraction path produced this row.
    #   ""     — legacy flat-catalog extractor (kpi_engine.engine.extract_kpis)
    #   "rule" — deterministic rule from kpi_engine.rules
    #   "llm"  — LLM fallback in kpi_engine.llm_extractor
    path: str = ""
    # Auto-promotion status set by Step 9's promote.py:
    #   "pending"   — default; awaiting validation / human review
    #   "published" — promoted into kpis_published
    #   "rejected"  — failed quote verification or sanity validators
    review_status: str = "pending"
    # Validator findings (Step 8). Each entry is a free-form string like
    # ``"capex_outside_band"``. Auto-promotion in Step 9 requires this
    # list to be empty.
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
