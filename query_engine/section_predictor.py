"""
Section predictor — maps (intent, entities, keywords) to a ranked list
of document section names where the answer is most likely to be found.

This gives the Tree Search Engine (Step 5) concrete section name hints
so it can match against the document's hierarchy nodes.

The mapping table covers common document types:
  annual reports, financial statements, research papers, technical docs.
"""

from __future__ import annotations

import re

# ── Section mapping table ──────────────────────────────────────────────────────
# Each entry: (condition_fn, section_list)
# condition_fn receives (intent, entities_flat, keywords_flat) → bool
# The FIRST matching entry determines the primary sections;
# subsequent matching entries add supplementary sections.

def _has(tokens: list[str], *terms: str) -> bool:
    """Return True if any term appears in the flattened token list."""
    for term in terms:
        if any(term.lower() in t.lower() for t in tokens):
            return True
    return False


_SECTION_RULES: list[tuple] = [
    # ── Financial metrics ──────────────────────────────────────────────────────
    (
        lambda i, e, k: _has(k + e, "revenue", "sales", "turnover"),
        ["Revenue Analysis", "Financial Results", "Income Statement",
         "Management Discussion and Analysis"],
    ),
    (
        lambda i, e, k: _has(k + e, "profit", "ebitda", "ebit", "margin", "pat"),
        ["Profit & Loss Statement", "Financial Results", "EBITDA Analysis",
         "Financial Statements"],
    ),
    (
        lambda i, e, k: _has(k + e, "cash flow", "free cash flow", "fcf"),
        ["Cash Flow Statement", "Liquidity", "Financial Statements"],
    ),
    (
        lambda i, e, k: _has(k + e, "debt", "borrowing", "loan", "leverage"),
        ["Balance Sheet", "Debt Schedule", "Financial Risk", "Notes to Accounts"],
    ),
    (
        lambda i, e, k: _has(k + e, "dividend", "distribution", "payout"),
        ["Dividend Policy", "Shareholder Returns", "Financial Highlights"],
    ),
    (
        lambda i, e, k: _has(k + e, "earnings per share", "eps"),
        ["EPS Analysis", "Financial Highlights", "Profit & Loss Statement"],
    ),
    (
        lambda i, e, k: _has(k + e, "return on equity", "roe", "return on capital"),
        ["Financial Ratios", "Financial Highlights", "Performance Metrics"],
    ),
    # ── Regional / geographic ──────────────────────────────────────────────────
    (
        lambda i, e, k: _has(e, "asia", "apac", "asia pacific"),
        ["Asia Operations", "Regional Performance", "Geographic Revenue",
         "International Business"],
    ),
    (
        lambda i, e, k: _has(e, "europe", "emea"),
        ["Europe Operations", "Regional Performance", "Geographic Revenue",
         "International Business"],
    ),
    (
        lambda i, e, k: _has(e, "india", "domestic"),
        ["India Operations", "Domestic Business", "Regional Performance"],
    ),
    (
        lambda i, e, k: _has(e, "north america", "us", "usa", "united states"),
        ["North America Operations", "US Business", "Regional Performance",
         "Geographic Revenue"],
    ),
    (
        lambda i, e, k: _has(k + e, "international", "global", "worldwide", "region"),
        ["Regional Performance", "Geographic Revenue", "International Business"],
    ),
    # ── Intent-based ──────────────────────────────────────────────────────────
    (
        lambda i, e, k: i == "growth_trend",
        ["Financial Highlights", "Management Discussion and Analysis",
         "Performance Review", "Key Performance Indicators"],
    ),
    (
        lambda i, e, k: i == "comparison",
        ["Comparative Financials", "Segment Analysis", "Year-on-Year Performance"],
    ),
    (
        lambda i, e, k: i == "definition",
        ["Glossary", "Notes to Accounts", "Definitions", "Accounting Policies"],
    ),
    (
        lambda i, e, k: i == "summary",
        ["Key Highlights", "Executive Summary", "MD&A", "Chairman's Message"],
    ),
    (
        lambda i, e, k: i == "table_lookup",
        ["Financial Statements", "Annexures", "Statistical Summary", "Data Tables"],
    ),
    # ── Topic-based ───────────────────────────────────────────────────────────
    (
        lambda i, e, k: _has(k, "risk", "uncertainty", "challenge"),
        ["Risk Factors", "Risk Management", "Key Risks", "Business Risks"],
    ),
    (
        lambda i, e, k: _has(k, "governance", "board", "director", "committee"),
        ["Corporate Governance", "Board of Directors", "Committees"],
    ),
    (
        lambda i, e, k: _has(k, "product", "pipeline", "drug", "medicine", "launch"),
        ["Product Portfolio", "R&D Pipeline", "Product Performance",
         "Business Overview"],
    ),
    (
        lambda i, e, k: _has(k, "employee", "workforce", "headcount", "human"),
        ["Human Resources", "People", "Workforce", "CSR"],
    ),
    (
        lambda i, e, k: _has(k, "environment", "sustainability", "esg", "climate"),
        ["ESG", "Sustainability Report", "Environment", "CSR"],
    ),
    (
        lambda i, e, k: _has(k, "strategy", "outlook", "future", "guidance"),
        ["Strategic Outlook", "Future Plans", "Management Discussion and Analysis",
         "Business Strategy"],
    ),
    (
        lambda i, e, k: _has(k, "acquisition", "merger", "subsidiary", "joint venture"),
        ["Business Acquisitions", "Subsidiaries", "M&A Activity",
         "Notes to Accounts"],
    ),
    (
        lambda i, e, k: _has(k, "tax", "taxation", "deferred tax"),
        ["Tax Disclosures", "Notes to Accounts", "Financial Statements"],
    ),
    (
        lambda i, e, k: _has(k, "inventory", "stock", "working capital"),
        ["Working Capital", "Balance Sheet", "Operations Review"],
    ),
    (
        lambda i, e, k: _has(k, "market", "share", "competitive", "industry"),
        ["Market Overview", "Industry Analysis", "Business Overview",
         "Management Discussion and Analysis"],
    ),
]

_DEFAULT_SECTIONS = ["Management Discussion and Analysis", "Financial Results",
                     "Business Overview"]


def predict_sections(
    intent: str,
    entities: dict[str, list[str]],
    keywords: list[str],
    max_sections: int = 5,
) -> list[str]:
    """Return a ranked list of likely document section names.

    Args:
        intent:       Classified intent string.
        entities:     Entity dict from extract_entities().
        keywords:     Keywords list from extract_keywords().
        max_sections: Maximum number of section names to return.

    Returns:
        Deduplicated list of section name strings (3–5 items).
    """
    # Flatten entity values into a single list for matching.
    entity_flat: list[str] = []
    for vals in entities.values():
        entity_flat.extend(vals)

    collected: list[str] = []
    for condition, sections in _SECTION_RULES:
        try:
            if condition(intent, entity_flat, keywords):
                for s in sections:
                    if s not in collected:
                        collected.append(s)
        except Exception:
            continue

    if not collected:
        collected = list(_DEFAULT_SECTIONS)

    return collected[:max_sections]
