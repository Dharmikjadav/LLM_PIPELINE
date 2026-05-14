"""KPI catalog — single source of truth for what we extract and how.

Adding a new KPI:
    Append a ``KPIDefinition`` entry below. Code in ``extractors/`` and
    ``classifier.py`` picks it up automatically.

Every definition declares:
    canonical       — stable key (snake_case) used in output JSON
    category        — high-level bucket (profitability|growth|...)
    label_aliases   — substrings to look for in table row labels (lowercase)
    value_shape     — 'percent' | 'currency' | 'ratio' | 'count'
    prose_patterns  — optional regexes (ONE capturing group = the numeric value)
                      applied to body text (case-insensitive). Use these only
                      when the prose phrasing is distinctive enough to avoid
                      false positives.

Aliases must be discriminative — single-word "value" or "year" will match
half the document.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Pattern


@dataclass(frozen=True)
class KPIDefinition:
    canonical:      str
    category:       str
    label_aliases:  tuple[str, ...]
    value_shape:    str                       # percent|currency|ratio|count
    prose_patterns: tuple[str, ...] = field(default_factory=tuple)

    def compiled_prose(self) -> list[Pattern[str]]:
        return [re.compile(p, re.IGNORECASE) for p in self.prose_patterns]


# ── KPI catalog ───────────────────────────────────────────────────────────────
# Order is informational. Lookup is by canonical name (unique).

CATALOG: tuple[KPIDefinition, ...] = (
    # ── Profitability ─────────────────────────────────────────────────────────
    KPIDefinition(
        canonical="revenue",
        category="profitability",
        # Bare "revenue" / "sales" are ambiguous on their own (segment vs
        # regional vs total), but length-prioritised match in match_label
        # ensures more specific aliases (e.g. "segment revenue",
        # "regional revenue") win over the generic catch-all when both
        # match a row label.
        label_aliases=("revenue from operations", "total revenue", "net revenue",
                       "turnover", "net sales", "total income",
                       "income from operations", "revenue", "sales"),
        value_shape="currency",
        prose_patterns=(
            r"revenue\s+(?:from\s+operations\s+)?(?:was|of|stood\s+at|at)\s*"
            r"(?:Rs\.?|INR|₹|\$|USD)?\s*([\d,\.]+)\s*(crore|cr|lakh|million|mn|billion|bn)?",
        ),
    ),
    KPIDefinition(
        canonical="ebitda",
        category="profitability",
        label_aliases=("ebitda", "operating profit before depreciation",
                       "earnings before interest tax depreciation"),
        value_shape="currency",
        prose_patterns=(
            r"EBITDA\s+(?:was|of|stood\s+at|at)\s*(?:Rs\.?|INR|₹|\$|USD)?\s*([\d,\.]+)\s*(crore|cr|lakh|million|mn|billion|bn)?",
        ),
    ),
    KPIDefinition(
        canonical="ebitda_margin",
        category="profitability",
        label_aliases=("ebitda margin", "ebitda %", "operating margin"),
        value_shape="percent",
        prose_patterns=(
            r"EBITDA\s+margin\s+(?:of|was|stood\s+at|at)?\s*([\d\.]+)\s*%",
            r"operating\s+margin\s+(?:of|was|stood\s+at|at)?\s*([\d\.]+)\s*%",
        ),
    ),
    KPIDefinition(
        canonical="pat",
        category="profitability",
        label_aliases=("profit after tax", "pat", "net profit", "net income",
                       "profit for the year"),
        value_shape="currency",
        prose_patterns=(
            r"(?:PAT|profit\s+after\s+tax|net\s+profit)\s+(?:of|was|stood\s+at|at)\s*"
            r"(?:Rs\.?|INR|₹|\$|USD)?\s*([\d,\.]+)\s*(crore|cr|lakh|million|mn|billion|bn)?",
        ),
    ),
    KPIDefinition(
        canonical="gross_profit",
        category="profitability",
        label_aliases=("gross profit",),
        value_shape="currency",
    ),
    KPIDefinition(
        canonical="gross_margin",
        category="profitability",
        label_aliases=("gross margin", "gross profit margin"),
        value_shape="percent",
        prose_patterns=(
            r"gross\s+margin\s+(?:of|was|stood\s+at|at)?\s*([\d\.]+)\s*%",
        ),
    ),
    KPIDefinition(
        canonical="net_margin",
        category="profitability",
        label_aliases=("net margin", "net profit margin", "pat margin"),
        value_shape="percent",
        prose_patterns=(
            r"net\s+(?:profit\s+)?margin\s+(?:of|was|stood\s+at|at)?\s*([\d\.]+)\s*%",
        ),
    ),
    KPIDefinition(
        canonical="eps",
        category="profitability",
        label_aliases=("earnings per share", "eps", "basic eps", "diluted eps"),
        value_shape="ratio",
        prose_patterns=(
            r"(?:basic\s+|diluted\s+)?EPS\s+(?:of|was|stood\s+at|at)?\s*"
            r"(?:Rs\.?|INR|₹|\$)?\s*([\d\.]+)",
        ),
    ),

    # ── Growth ────────────────────────────────────────────────────────────────
    KPIDefinition(
        canonical="revenue_growth",
        category="growth",
        label_aliases=("revenue growth", "growth in revenue", "yoy revenue growth",
                       "sales growth"),
        value_shape="percent",
        prose_patterns=(
            r"revenue\s+(?:grew|grew\s+by|increased\s+by|rose\s+by)\s+([\d\.]+)\s*%",
            r"revenue\s+growth\s+(?:of|was|at)?\s*([\d\.]+)\s*%",
        ),
    ),
    KPIDefinition(
        canonical="profit_growth",
        category="growth",
        label_aliases=("profit growth", "growth in profit", "yoy profit growth",
                       "pat growth"),
        value_shape="percent",
        prose_patterns=(
            r"(?:PAT|profit)\s+(?:grew|grew\s+by|increased\s+by|rose\s+by)\s+([\d\.]+)\s*%",
        ),
    ),
    KPIDefinition(
        canonical="ebitda_growth",
        category="growth",
        label_aliases=("ebitda growth", "growth in ebitda"),
        value_shape="percent",
        prose_patterns=(
            r"EBITDA\s+(?:grew|grew\s+by|increased\s+by|rose\s+by)\s+([\d\.]+)\s*%",
        ),
    ),
    KPIDefinition(
        canonical="cagr",
        category="growth",
        label_aliases=("cagr", "compound annual growth rate"),
        value_shape="percent",
        prose_patterns=(
            r"CAGR\s+(?:of|was|at)?\s*([\d\.]+)\s*%",
        ),
    ),
    KPIDefinition(
        canonical="volume_growth",
        category="growth",
        label_aliases=("volume growth", "yoy volume growth"),
        value_shape="percent",
        prose_patterns=(
            r"volume(?:s)?\s+(?:grew|increased)\s+(?:by\s+)?([\d\.]+)\s*%",
        ),
    ),

    # ── Geographic / Segment ──────────────────────────────────────────────────
    KPIDefinition(
        canonical="regional_revenue",
        category="geographic",
        label_aliases=("regional revenue", "revenue by region", "revenue by geography",
                       "geographic revenue", "asia revenue", "us revenue", "europe revenue",
                       "india revenue", "emerging markets revenue", "rest of world"),
        value_shape="currency",
    ),
    KPIDefinition(
        canonical="regional_revenue_growth",
        category="growth",
        label_aliases=("asia revenue growth", "us revenue growth", "europe revenue growth",
                       "india revenue growth", "regional revenue growth"),
        value_shape="percent",
        prose_patterns=(
            r"(?:Asia|US|Europe|India|North\s+America|Emerging\s+Markets|RoW|rest\s+of\s+world)\s+"
            r"(?:business\s+)?(?:revenue\s+)?(?:grew|increased|rose)\s+(?:by\s+)?([\d\.]+)\s*%",
        ),
    ),
    KPIDefinition(
        canonical="segment_revenue",
        category="segment",
        label_aliases=("segment revenue", "revenue by segment", "business segment revenue"),
        value_shape="currency",
    ),

    # ── Operational ───────────────────────────────────────────────────────────
    KPIDefinition(
        canonical="r_and_d",
        category="operational",
        label_aliases=("r&d", "r & d", "research and development",
                       "r&d expenditure", "r&d spend", "r&d expense", "research expenses"),
        value_shape="currency",
        prose_patterns=(
            r"(?:R\s*&\s*D|research\s+and\s+development)\s+(?:expenditure|spend|expense)?\s*"
            r"(?:of|was|stood\s+at|at)?\s*(?:Rs\.?|INR|₹|\$|USD)?\s*([\d,\.]+)\s*"
            r"(crore|cr|lakh|million|mn|billion|bn)?",
        ),
    ),
    KPIDefinition(
        canonical="capex",
        category="operational",
        label_aliases=("capex", "capital expenditure", "capital investment"),
        value_shape="currency",
        prose_patterns=(
            r"(?:capex|capital\s+expenditure)\s+(?:of|was|stood\s+at|at)?\s*"
            r"(?:Rs\.?|INR|₹|\$|USD)?\s*([\d,\.]+)\s*(crore|cr|lakh|million|mn|billion|bn)?",
        ),
    ),
    KPIDefinition(
        canonical="utilization",
        category="operational",
        label_aliases=("capacity utilization", "capacity utilisation", "utilization rate",
                       "utilisation rate"),
        value_shape="percent",
    ),

    # ── Balance sheet ─────────────────────────────────────────────────────────
    KPIDefinition(
        canonical="total_debt",
        category="balance_sheet",
        label_aliases=("total debt", "borrowings", "total borrowings",
                       "long term borrowings", "non-current borrowings"),
        value_shape="currency",
    ),
    KPIDefinition(
        canonical="net_debt",
        category="balance_sheet",
        label_aliases=("net debt",),
        value_shape="currency",
    ),
    KPIDefinition(
        canonical="working_capital",
        category="balance_sheet",
        label_aliases=("working capital", "net working capital"),
        value_shape="currency",
    ),
    KPIDefinition(
        canonical="inventory",
        category="balance_sheet",
        label_aliases=("inventories", "inventory", "stock in trade"),
        value_shape="currency",
    ),
    KPIDefinition(
        canonical="roe",
        category="profitability",
        label_aliases=("return on equity", "roe"),
        value_shape="percent",
        prose_patterns=(
            r"(?:return\s+on\s+equity|ROE)\s+(?:of|was|stood\s+at|at)?\s*([\d\.]+)\s*%",
        ),
    ),
    KPIDefinition(
        canonical="roce",
        category="profitability",
        label_aliases=("return on capital employed", "roce"),
        value_shape="percent",
        prose_patterns=(
            r"(?:return\s+on\s+capital\s+employed|ROCE)\s+(?:of|was|stood\s+at|at)?\s*([\d\.]+)\s*%",
        ),
    ),
    KPIDefinition(
        canonical="roa",
        category="profitability",
        label_aliases=("return on assets", "roa"),
        value_shape="percent",
    ),

    # ── Cash flow ─────────────────────────────────────────────────────────────
    KPIDefinition(
        canonical="cash_flow_from_operations",
        category="cashflow",
        label_aliases=("cash flow from operations", "cash from operating activities",
                       "operating cash flow", "net cash from operating activities"),
        value_shape="currency",
    ),
    KPIDefinition(
        canonical="free_cash_flow",
        category="cashflow",
        label_aliases=("free cash flow", "fcf"),
        value_shape="currency",
    ),
    KPIDefinition(
        canonical="dividend",
        category="shareholder",
        label_aliases=("dividend per share", "dividend declared", "interim dividend",
                       "final dividend"),
        value_shape="currency",
    ),

    # ── Customer / industry-specific (pharma) ─────────────────────────────────
    KPIDefinition(
        canonical="arpu",
        category="customer",
        label_aliases=("arpu", "average revenue per user"),
        value_shape="currency",
    ),
    KPIDefinition(
        canonical="subscriber_count",
        category="customer",
        label_aliases=("subscribers", "subscriber count", "number of subscribers"),
        value_shape="count",
    ),

    # ── Asset management / investment funds ──────────────────────────────────
    KPIDefinition(
        canonical="aum",
        category="asset_management",
        label_aliases=("aum", "assets under management",
                       "total assets under management", "average aum"),
        value_shape="currency",
        prose_patterns=(
            r"(?:AUM|assets\s+under\s+management)\s+(?:of|was|stood\s+at|at)?\s*"
            r"(?:Rs\.?|INR|₹|\$|USD)?\s*([\d,\.]+)\s*"
            r"(crore|cr|lakh|million|mn|billion|bn|trillion|tn)?",
        ),
    ),
    KPIDefinition(
        canonical="nav",
        category="asset_management",
        label_aliases=("nav per unit", "net asset value", "nav"),
        value_shape="currency",
        prose_patterns=(
            r"(?:NAV|net\s+asset\s+value)\s+(?:per\s+unit\s+)?"
            r"(?:of|was|stood\s+at|at)?\s*(?:Rs\.?|INR|₹|\$)?\s*([\d,\.]+)",
        ),
    ),
    KPIDefinition(
        canonical="sip_inflow",
        category="asset_management",
        label_aliases=("sip inflow", "sip flow", "systematic investment plan",
                       "monthly sip"),
        value_shape="currency",
    ),

    # ── Recurring-revenue / SaaS ─────────────────────────────────────────────
    KPIDefinition(
        canonical="arr",
        category="recurring_revenue",
        label_aliases=("arr", "annual recurring revenue", "annualized recurring revenue"),
        value_shape="currency",
        prose_patterns=(
            r"(?:ARR|annual\s+recurring\s+revenue)\s+(?:of|was|stood\s+at|at)?\s*"
            r"(?:Rs\.?|INR|₹|\$|USD)?\s*([\d,\.]+)\s*"
            r"(crore|cr|million|mn|billion|bn)?",
        ),
    ),
    KPIDefinition(
        canonical="mrr",
        category="recurring_revenue",
        label_aliases=("mrr", "monthly recurring revenue"),
        value_shape="currency",
    ),
    KPIDefinition(
        canonical="ltv",
        category="recurring_revenue",
        label_aliases=("ltv", "lifetime value", "customer lifetime value"),
        value_shape="currency",
    ),
    KPIDefinition(
        canonical="cac",
        category="recurring_revenue",
        label_aliases=("cac", "customer acquisition cost"),
        value_shape="currency",
    ),
    KPIDefinition(
        canonical="ltv_cac_ratio",
        category="recurring_revenue",
        label_aliases=("ltv/cac", "ltv:cac", "ltv to cac",
                       "ltv to cac ratio", "ltv-to-cac"),
        value_shape="ratio",
    ),
    KPIDefinition(
        canonical="net_retention",
        category="recurring_revenue",
        label_aliases=("net retention", "net revenue retention",
                       "nrr", "net dollar retention"),
        value_shape="percent",
    ),
    KPIDefinition(
        canonical="gross_retention",
        category="recurring_revenue",
        label_aliases=("gross retention", "gross revenue retention", "grr"),
        value_shape="percent",
    ),
    KPIDefinition(
        canonical="churn",
        category="recurring_revenue",
        label_aliases=("churn", "churn rate", "logo churn", "revenue churn"),
        value_shape="percent",
    ),

    # ── E-commerce / marketplace ─────────────────────────────────────────────
    KPIDefinition(
        canonical="gmv",
        category="ecommerce",
        label_aliases=("gmv", "gross merchandise value",
                       "gross merchandise volume"),
        value_shape="currency",
        prose_patterns=(
            r"(?:GMV|gross\s+merchandise\s+(?:value|volume))\s+"
            r"(?:of|was|stood\s+at|at)?\s*(?:Rs\.?|INR|₹|\$|USD)?\s*"
            r"([\d,\.]+)\s*(crore|cr|million|mn|billion|bn)?",
        ),
    ),
    KPIDefinition(
        canonical="aov",
        category="ecommerce",
        label_aliases=("aov", "average order value"),
        value_shape="currency",
    ),
    KPIDefinition(
        canonical="take_rate",
        category="ecommerce",
        label_aliases=("take rate", "platform commission", "commission rate"),
        value_shape="percent",
    ),

    # ── Per-share / equity ───────────────────────────────────────────────────
    KPIDefinition(
        canonical="bvps",
        category="profitability",
        label_aliases=("bvps", "book value per share", "book value/share",
                       "book value (per share)"),
        value_shape="ratio",
        prose_patterns=(
            r"(?:BVPS|book\s+value\s+per\s+share)\s+(?:of|was|stood\s+at|at)?\s*"
            r"(?:Rs\.?|INR|₹|\$)?\s*([\d\.]+)",
        ),
    ),
    KPIDefinition(
        canonical="dps",
        category="shareholder",
        label_aliases=("dividend per share", "dps"),
        value_shape="ratio",
        prose_patterns=(
            r"(?:DPS|dividend\s+per\s+share)\s+(?:of|was|stood\s+at|at)?\s*"
            r"(?:Rs\.?|INR|₹|\$)?\s*([\d\.]+)",
        ),
    ),
    KPIDefinition(
        canonical="dividend_payout_ratio",
        category="shareholder",
        label_aliases=("dividend payout ratio", "payout ratio"),
        value_shape="percent",
        prose_patterns=(
            r"(?:dividend\s+)?payout\s+ratio\s+(?:of|was|stood\s+at|at)?\s*"
            r"([\d\.]+)\s*%",
        ),
    ),

    # ── Cash-flow margins / coverage ─────────────────────────────────────────
    KPIDefinition(
        canonical="fcf_margin",
        category="cashflow",
        label_aliases=("fcf margin", "free cash flow margin",
                       "free cash flow %"),
        value_shape="percent",
        prose_patterns=(
            r"(?:FCF|free\s+cash\s+flow)\s+margin\s+(?:of|was|stood\s+at|at)?\s*"
            r"([\d\.]+)\s*%",
        ),
    ),
    KPIDefinition(
        canonical="interest_coverage",
        category="balance_sheet",
        label_aliases=("interest coverage", "interest coverage ratio",
                       "icr"),
        value_shape="ratio",
    ),
    KPIDefinition(
        canonical="debt_to_equity",
        category="balance_sheet",
        label_aliases=("debt to equity", "debt-to-equity", "d/e ratio",
                       "d:e ratio", "debt equity ratio"),
        value_shape="ratio",
        prose_patterns=(
            r"(?:debt[- ]to[- ]equity|D[/:]E)\s+(?:ratio\s+)?"
            r"(?:of|was|stood\s+at|at)?\s*([\d\.]+)",
        ),
    ),

    # ── Tax / regulatory ─────────────────────────────────────────────────────
    KPIDefinition(
        canonical="effective_tax_rate",
        category="profitability",
        label_aliases=("effective tax rate", "etr"),
        value_shape="percent",
        prose_patterns=(
            r"(?:effective\s+tax\s+rate|ETR)\s+(?:of|was|stood\s+at|at)?\s*"
            r"([\d\.]+)\s*%",
        ),
    ),
    KPIDefinition(
        canonical="contingent_liabilities",
        category="balance_sheet",
        label_aliases=("contingent liabilities", "contingent liability"),
        value_shape="currency",
    ),
    KPIDefinition(
        canonical="deferred_tax",
        category="balance_sheet",
        label_aliases=("deferred tax", "deferred tax liability",
                       "deferred tax asset", "net deferred tax"),
        value_shape="currency",
    ),
    KPIDefinition(
        canonical="mat_credit",
        category="balance_sheet",
        label_aliases=("mat credit", "minimum alternate tax credit",
                       "mat credit entitlement"),
        value_shape="currency",
    ),
)


# ── Lookup helpers ────────────────────────────────────────────────────────────

_BY_CANONICAL: dict[str, KPIDefinition] = {d.canonical: d for d in CATALOG}


def lookup_definition(canonical: str) -> KPIDefinition | None:
    """Return the catalog entry for a canonical name, or None."""
    return _BY_CANONICAL.get(canonical)


def all_definitions() -> tuple[KPIDefinition, ...]:
    return CATALOG


def match_label(label: str) -> KPIDefinition | None:
    """Find the catalog entry whose alias appears in (lowered) ``label``.

    Picks the LONGEST matching alias across the entire catalog. Without
    this, a generic alias like ``"fcf"`` (in ``free_cash_flow``) wins
    against a specific row label like ``"FCF margin"`` purely because
    its definition appears earlier in CATALOG. Length-prioritised
    matching keeps ``fcf_margin`` correctly distinct from
    ``free_cash_flow`` and ``net_retention`` from ``revenue``.

    Ties are broken by catalog declaration order (first wins).
    """
    if not label:
        return None
    lab = label.lower().strip()
    best_defn: KPIDefinition | None = None
    best_len: int = 0
    for defn in CATALOG:
        for alias in defn.label_aliases:
            if alias in lab and len(alias) > best_len:
                best_defn = defn
                best_len = len(alias)
    return best_defn
