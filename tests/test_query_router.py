"""Tests for ``lib.query_router.route_query``."""

from __future__ import annotations

import pytest

from lib.query_router import (
    ROUTE_CHART,
    ROUTE_COMPARISON,
    ROUTE_DEFAULT,
    ROUTE_METADATA,
    ROUTE_TABLE,
    route_query,
)


@pytest.mark.parametrize("query", [
    "What is the CIN?",
    "Give me CIN number",
    "scrip code please",
    "What is the GSTIN?",
    "registered office address",
    "email id of the company",
])
def test_metadata_route(query):
    d = route_query(query)
    assert d.route == ROUTE_METADATA
    assert d.use_metadata_lookup is True


@pytest.mark.parametrize("query", [
    "What was Q4 revenue?",
    "ebitda margin in 2024",
    "total profit by segment",
    "what is the percentage growth",
])
def test_table_route_for_financial_queries(query):
    d = route_query(query)
    assert d.route == ROUTE_TABLE
    assert d.budget_overrides is not None
    assert d.budget_overrides["TABLE_BUDGET_FRACTION"] == 0.70


@pytest.mark.parametrize("query", [
    "describe the donut chart on page 22",
    "what's in the bar chart of business mix",
    "revenue share breakdown across geographies",
])
def test_chart_route(query):
    d = route_query(query)
    assert d.route == ROUTE_CHART
    assert d.budget_overrides["IMAGE_BUDGET_FRACTION"] == 0.55


@pytest.mark.parametrize("query", [
    "Compare 2020 revenue vs 2019",
    "growth from FY20 to FY21",
    "difference between Asia and Europe revenue",
])
def test_comparison_route(query):
    d = route_query(query)
    assert d.route == ROUTE_COMPARISON


@pytest.mark.parametrize("query", [
    "Tell me about the company's mission",
    "What does the chairman say about the future",
])
def test_default_route(query):
    d = route_query(query)
    assert d.route == ROUTE_DEFAULT


def test_intent_label_overrides_heuristic():
    # Even without keywords, an explicit intent label routes correctly.
    d = route_query("any phrasing", intent={"intent": "metadata_lookup"})
    assert d.route == ROUTE_METADATA


def test_table_plus_comparison_routes_to_comparison():
    """Comparison wins over plain table when both signals are present."""
    d = route_query("Compare Q4 revenue versus Q3 revenue")
    assert d.route == ROUTE_COMPARISON
