"""Rule-first KPI extractors (Pass B, deterministic layer).

Each module under this package exposes a single ``extract`` function:

    def extract(
        ctx: RuleContext,
    ) -> list[KPIRow]:
        ...

The :class:`kpi_engine.rules._helpers.RuleContext` carries everything a
rule could need (unified pages, candidates filtered for this KPI, the
caller's default period and consolidation flag, and the ``doc_id``).

Why one module per KPI
──────────────────────
Each rule has its own domain heuristics — ARPOB lives in operational
metrics dashboards, formulation geography lives in segmental tables,
R&D % lives in P&L notes. Sharing one big extractor would conflate
all of these and make targeted fixes painful when one rule needs to
change.

A registry maps ``kpi_key`` → ``extract``. The runner in
:mod:`kpi_engine.rule_runner` looks up the rule per discovered KPI,
runs it, and collects the results. Discovered candidates with no
registered rule fall through to the LLM extractor (Step 7).

Rules emit :class:`kpi_engine.models.kpi.KPIRow` objects with:
    * ``confidence = 0.95``       — rule-path confidence is fixed; the
                                    validator (Step 8) and promotion
                                    gate (Step 9) re-examine it.
    * ``source_type``             — ``"table"`` | ``"prose"`` |
                                    ``"computed"``.
    * ``context``                 — verbatim slice of the source text.
                                    Step 7 promotes this to
                                    ``exact_quote`` for the
                                    quote_verifier.
"""

from __future__ import annotations

from typing import Callable

from kpi_engine.models.kpi import KPIRow
from kpi_engine.rules._helpers import RuleContext

# Lazy imports — each rule module is only imported when its extract()
# is first invoked, so a typo in one rule doesn't break the whole
# package import chain.

_RULES: dict[str, Callable[[RuleContext], list[KPIRow]]] = {}


def _lazy_register(kpi_key: str, module_path: str, attr: str = "extract") -> None:
    """Register ``kpi_key`` to call ``<module_path>.<attr>(ctx)`` on demand."""

    def _trampoline(ctx: RuleContext) -> list[KPIRow]:
        import importlib
        mod = importlib.import_module(module_path)
        fn = getattr(mod, attr)
        return fn(ctx)

    _RULES[kpi_key] = _trampoline


_lazy_register("rnd_pct_revenue",            "kpi_engine.rules.rnd_pct_revenue")
_lazy_register("capex_total",                "kpi_engine.rules.capex_total")
_lazy_register("total_employees",            "kpi_engine.rules.total_employees")
_lazy_register("formulation_sales_geo",      "kpi_engine.rules.formulation_sales_geo")
_lazy_register("domestic_export_revenue_pct", "kpi_engine.rules.domestic_export_revenue_pct")
_lazy_register("arpob",                      "kpi_engine.rules.arpob")


def get_rule(kpi_key: str) -> Callable[[RuleContext], list[KPIRow]] | None:
    """Return the registered extract callable, or ``None`` for no rule."""
    return _RULES.get(kpi_key)


def registered_kpis() -> list[str]:
    """Return the list of KPI keys with a deterministic rule registered."""
    return sorted(_RULES)


# The geography rule fans out into four formulation_sales_<region> rows
# under one logical KPI. When a discovered candidate names one of those
# region keys directly, dispatch to the same shared extractor.
for _alias in (
    "formulation_sales_total",
    "formulation_sales_domestic",
    "formulation_sales_us",
    "formulation_sales_emerging_markets",
    "formulation_sales_rest_of_world",
):
    if _alias not in _RULES:
        _lazy_register(_alias, "kpi_engine.rules.formulation_sales_geo")


__all__ = ["get_rule", "registered_kpis", "RuleContext", "KPIRow"]
