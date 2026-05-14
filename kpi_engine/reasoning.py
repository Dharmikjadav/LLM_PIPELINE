"""Pure numeric helpers used by Phase 3 KPI reasoning.

No I/O, no catalog lookups — just math. The orchestration layer
(``lib/kpi_loader.compute_facts``) decides which KPI rows to feed to which
helper and how to render the result.

Convention: a return of ``None`` means "the inputs were invalid for this
formula" (zero baseline, negative span, mismatched units). Callers should
quietly skip None and never surface a fabricated number.
"""

from __future__ import annotations

import math


def pct_change(prev: float, curr: float) -> float | None:
    """Percent change from ``prev`` to ``curr``: ((curr - prev) / |prev|) * 100.

    Returns ``None`` when ``prev`` is zero (undefined).
    Uses |prev| in the denominator so going from -100 to -50 reads as a
    +50% change, matching how analysts typically describe it.
    """
    if prev is None or curr is None:
        return None
    if prev == 0:
        return None
    return ((curr - prev) / abs(prev)) * 100.0


def yoy_growth(prev_year_value: float, curr_year_value: float) -> float | None:
    """Year-over-year growth rate. Alias of :func:`pct_change`."""
    return pct_change(prev_year_value, curr_year_value)


def cagr(start_value: float, end_value: float, years: float) -> float | None:
    """Compound Annual Growth Rate over ``years``.

    Formula: ((end / start) ** (1 / years) - 1) * 100.
    Returns ``None`` if start <= 0, end <= 0, or years <= 0 (CAGR only
    defined on positive bases over positive spans).
    """
    if start_value is None or end_value is None or years is None:
        return None
    if start_value <= 0 or end_value <= 0 or years <= 0:
        return None
    try:
        ratio = end_value / start_value
        return (math.pow(ratio, 1.0 / years) - 1.0) * 100.0
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def difference(a: float, b: float) -> float | None:
    """Simple subtraction (b - a). Returns None on missing inputs."""
    if a is None or b is None:
        return None
    return b - a


def average(values: list[float]) -> float | None:
    """Mean of non-None values. Returns None on empty list."""
    if not values:
        return None
    nums = [v for v in values if v is not None]
    if not nums:
        return None
    return sum(nums) / len(nums)
