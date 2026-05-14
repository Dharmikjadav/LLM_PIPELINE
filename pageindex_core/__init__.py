"""
pageindex_core — local-Ollama port of VectifyAI/PageIndex.

Public API
──────────
    from pageindex_core import page_index, to_tree_index_format

    result = page_index("input.pdf", model="ollama/llama3.2")
    tree   = to_tree_index_format(result, total_pages=...)

Lazy imports: ``page_index`` and ``page_index_main`` are only resolved on first
access, so code paths that only need the pure-python ``adapter`` (no litellm
required) can still import this package when litellm / pyyaml aren't installed.
"""

from __future__ import annotations

from pageindex_core.adapter import to_tree_index_format, write_tree_index_json

__all__ = [
    "page_index",
    "page_index_main",
    "to_tree_index_format",
    "write_tree_index_json",
]


def __getattr__(name: str):
    if name in ("page_index", "page_index_main"):
        from pageindex_core.page_index import page_index, page_index_main  # noqa: PLC0415
        globals()["page_index"] = page_index
        globals()["page_index_main"] = page_index_main
        return globals()[name]
    raise AttributeError(f"module 'pageindex_core' has no attribute {name!r}")
