"""Relationship dataclass + relation type constants.

Output JSON schema (as written to ``output/relationships.json``)::

    {
      "version":  1,
      "doc_id":   str,
      "built_at": float,                  # unix timestamp
      "entities": {entity_id: dict},      # node attribute lookup
      "edges":    [Relationship.to_dict(), ...],
      "by_entity": {entity_id: [edge_idx, ...]}   # adjacency list
    }

Entity IDs use a stable scheme so query-time lookup is a plain dict get:
- pages:   "page:N"   (e.g. "page:14")
- KPIs:    "kpi:<canonical>:<year>"  (e.g. "kpi:revenue:2023")
- tables:  the existing ``table_id`` (e.g. "tbl_014_00")
- images:  the existing ``image_id`` (e.g. "img_022_001")

Relations are typed (see ``RELATIONS``); query-time expansion picks
edges by relation type weighted by the query intent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


# Canonical relation labels. Keep this list closed so query-time logic
# can switch on it without surprises.
SAME_SECTION    = "same_section"        # both entities live under the same tree node
PARENT_CHILD    = "parent_child"        # tree-hierarchy parent → child link
SAME_KPI        = "same_kpi"            # two pages mention the same canonical KPI
YEAR_PAIR       = "year_pair"           # same KPI, adjacent or near year
PERIOD_PAIR     = "period_pair"         # same KPI + year, different quarters
SAME_TABLE      = "same_table"          # different page references, same table_id base
TABLE_CHART     = "table_chart"         # table on page N, chart on page M
CITED           = "cited"               # text "see page N" / "Table 4.2" link

RELATIONS: tuple[str, ...] = (
    SAME_SECTION, PARENT_CHILD, SAME_KPI, YEAR_PAIR, PERIOD_PAIR,
    SAME_TABLE, TABLE_CHART, CITED,
)

# Default relation weights. Higher = stronger signal for query expansion.
# Tuned so that exact-KPI matches dominate over broad section-membership
# but cited references are kept in the candidate pool.
RELATION_WEIGHTS: dict[str, float] = {
    SAME_KPI:     0.85,
    YEAR_PAIR:    0.90,
    PERIOD_PAIR:  0.95,
    SAME_TABLE:   0.80,
    TABLE_CHART:  0.70,
    PARENT_CHILD: 0.60,
    SAME_SECTION: 0.40,
    CITED:        0.55,
}


@dataclass(frozen=True)
class Relationship:
    """One directed edge between two entities."""

    source: str          # entity id
    target: str          # entity id
    relation: str        # one of RELATIONS
    weight: float = 1.0  # 0..1 ; query-time score multiplier
    detail: str = ""     # optional human-readable context, e.g. "via revenue:2023"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
