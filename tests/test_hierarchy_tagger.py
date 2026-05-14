"""Unit tests for :mod:`table_engine.processors.hierarchy_tagger` and the
``tag_view`` function in :mod:`table_engine.processors.semantic_tagger`.

Eight cases total: 4 hierarchy shapes + 4 view shapes.
"""

from __future__ import annotations

import pytest

from table_engine.models.table_data import ExtractedTable
from table_engine.processors.hierarchy_tagger import tag_hierarchy
from table_engine.processors.semantic_tagger import tag_view


# ── Helpers ──────────────────────────────────────────────────────────────────

def _mk_table(
    rows: list[list[str]],
    *,
    title: str = "",
    headers: list[str] | None = None,
) -> ExtractedTable:
    """Construct a minimal ExtractedTable for tagger tests."""
    return ExtractedTable(
        table_id="tbl_001_00",
        page_number=1,
        title=title,
        headers=headers if headers is not None else ["Particulars", "FY24", "FY23"],
        rows=rows,
        units="₹ in Cr",
        bbox=[0.0, 0.0, 100.0, 100.0],
        confidence=0.85,
        extraction_method="plumber",
    )


def _row_types(table: ExtractedTable) -> list[str]:
    return [m["row_type"] for m in table.row_meta]


# ── Hierarchy: 4 shapes ──────────────────────────────────────────────────────

def test_hierarchy_balance_sheet_assets_block() -> None:
    """Indented children under a section header roll up to a subtotal,
    and an all-caps TOTAL line at indent 0 reads as grand_total."""
    rows = [
        ["Non-current assets",                "",      ""    ],
        ["  Property, plant and equipment",   "1,234", "1,100"],
        ["  Capital work-in-progress",        "234",   "210" ],
        ["Total non-current assets",          "1,468", "1,310"],
        ["TOTAL ASSETS",                      "2,925", "2,662"],
    ]
    t = _mk_table(rows)
    tag_hierarchy(t)
    assert _row_types(t) == ["header", "leaf", "leaf", "subtotal", "grand_total"]
    # Indented leaves carry the parent header on their parent_path.
    assert t.row_meta[1]["parent_path"] == ["Non-current assets"]
    assert t.row_meta[2]["parent_path"] == ["Non-current assets"]
    # Subtotal at indent 0 has no parent.
    assert t.row_meta[3]["parent_path"] == []
    # Grand total at indent 0 has no parent.
    assert t.row_meta[4]["parent_path"] == []


def test_hierarchy_revenue_breakdown_with_subtotals_only() -> None:
    """Two subtotal lines under one section, no grand total."""
    rows = [
        ["Revenue from operations", "",       ""     ],
        ["  India",                  "5,000",  "4,500"],
        ["  Exports",                "8,000",  "7,200"],
        ["Total revenue",            "13,000", "11,700"],
    ]
    t = _mk_table(rows)
    tag_hierarchy(t)
    assert _row_types(t) == ["header", "leaf", "leaf", "subtotal"]
    assert t.row_meta[1]["parent_path"] == ["Revenue from operations"]
    assert t.row_meta[2]["parent_path"] == ["Revenue from operations"]


def test_hierarchy_grand_total_phrase() -> None:
    """``Total equity and liabilities`` is grand_total, not subtotal."""
    rows = [
        ["Total equity and liabilities", "5,000", "4,800"],
    ]
    t = _mk_table(rows)
    tag_hierarchy(t)
    assert _row_types(t) == ["grand_total"]


def test_hierarchy_flat_table_all_leaves() -> None:
    """A flat table with no section headers and no totals — every row is
    a leaf with empty parent_path."""
    rows = [
        ["Revenue",       "10,000", "9,000"],
        ["Cost of goods", "6,000",  "5,500"],
        ["Gross profit",  "4,000",  "3,500"],
    ]
    t = _mk_table(rows)
    tag_hierarchy(t)
    assert _row_types(t) == ["leaf", "leaf", "leaf"]
    assert all(m["parent_path"] == [] for m in t.row_meta)


# ── View: 4 shapes ───────────────────────────────────────────────────────────

def test_view_standalone_from_title() -> None:
    t = _mk_table([["Revenue", "10,000", "9,000"]],
                  title="Standalone Statement of Profit and Loss")
    assert tag_view(t) == "standalone"
    assert t.view == "standalone"


def test_view_consolidated_from_title() -> None:
    t = _mk_table([["Revenue", "10,000", "9,000"]],
                  title="Consolidated Balance Sheet as at March 31, 2024")
    assert tag_view(t) == "consolidated"
    assert t.view == "consolidated"


def test_view_none_when_neither_keyword_present() -> None:
    t = _mk_table([["R&D spend", "1,200", "1,000"]],
                  title="Operational metrics — research investment")
    assert tag_view(t) is None
    assert t.view is None


def test_view_none_when_both_keywords_present() -> None:
    """A comparison table that mentions both terms — ambiguous → None.

    Real example: a summary section that lists both standalone and
    consolidated revenue side by side. We refuse to guess and let
    downstream code skip the row.
    """
    t = _mk_table([["Revenue", "10,000", "9,000"]],
                  title="Standalone vs Consolidated Highlights")
    assert tag_view(t) is None
