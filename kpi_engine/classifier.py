"""Map a canonical KPI name to its high-level category.

Categories follow the user spec:
    profitability | growth | operational | balance_sheet | cashflow
    | segment | geographic | shareholder | manufacturing | sales | customer

The mapping is sourced from the catalog (each ``KPIDefinition`` already
declares its ``category``), so this module is a thin convenience over
``catalog.lookup``. Kept as its own file so future routing/aggregation code
imports a stable surface.
"""

from __future__ import annotations

from kpi_engine.catalog import lookup_definition

UNKNOWN_CATEGORY = "uncategorised"


def category_for(canonical: str) -> str:
    """Return the category for a canonical KPI name.

    Falls back to ``UNKNOWN_CATEGORY`` if the canonical name isn't in the
    catalog — this happens when callers synthesise rows from elsewhere; we
    don't want a missing entry to crash the pipeline.
    """
    defn = lookup_definition(canonical)
    return defn.category if defn else UNKNOWN_CATEGORY
