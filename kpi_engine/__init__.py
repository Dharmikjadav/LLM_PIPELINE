"""KPI extraction engine — Phase 1 (heuristic, JSON-only).

Reads pdf_parser + table_engine output and emits structured KPI rows to
``kpi_engine/output/json/``. No LLM, no Mongo, no retrieval/QA wiring.

Public API
──────────
    from kpi_engine.engine import extract_kpis
    from kpi_engine.models.kpi import KPIRow
"""
