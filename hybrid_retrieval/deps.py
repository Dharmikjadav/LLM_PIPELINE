"""Dependency probe — kept in its own module so ``__init__`` can expose
``HYBRID_AVAILABLE`` without paying a heavy import even on the failure path.
"""

from __future__ import annotations


def _probe() -> tuple[bool, list[str]]:
    missing: list[str] = []
    for mod in ("torch", "sentence_transformers", "faiss"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    return (not missing), missing


HYBRID_AVAILABLE, MISSING_DEPS = _probe()
