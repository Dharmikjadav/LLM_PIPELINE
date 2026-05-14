"""Relationship engine — lightweight cross-page linking for the PageIndex
RAG system.

Builds an in-memory + on-disk JSON graph of relationships between
pages, KPIs, tables, and images. Used by the query path to expand the
candidate set for comparison / multi-entity queries without rebuilding
PageIndex retrieval.

Public API
──────────
- ``build_relationships(pages_dir, tables_dir, images_dir, kpi_dir,
  tree_path, out_path)`` — main entry called by ``run_pipeline.py``.
- ``Relationship`` — dataclass for one edge.

The output JSON shape is documented in ``models.py``.
"""

from __future__ import annotations

from relationship_engine.models import Relationship

__all__ = ["Relationship", "build_relationships"]


def __getattr__(name: str):
    if name == "build_relationships":
        from relationship_engine.builder import build_relationships as _b
        return _b
    raise AttributeError(name)
