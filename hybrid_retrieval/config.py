"""Tunables for the hybrid retrieval layer.

Every value can be overridden via environment variable so users can flip
behaviour without editing the file (and so api_server can pass per-process
config in container deploys).
"""

from __future__ import annotations

import os


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


# ── Models ──────────────────────────────────────────────────────────────────
TEXT_MODEL  = os.environ.get("PAGEINDEX_TEXT_EMB_MODEL", "BAAI/bge-m3")
IMAGE_MODEL = os.environ.get("PAGEINDEX_IMAGE_EMB_MODEL", "clip-ViT-B-32")
TEXT_DIM    = 1024     # BGE-M3 dense; auto-detected at first encode in case
                       # the user swaps to bge-base (768) or e5-large (1024).
IMAGE_DIM   = 512      # CLIP ViT-B/32

# ── Device ──────────────────────────────────────────────────────────────────
# Default to CPU. The QA / vision Ollama models already saturate the GPU on a
# 16 GB card; sharing causes OOMs. Override with PAGEINDEX_EMB_DEVICE=cuda
# only when you've confirmed Ollama isn't loaded or you have a 24 GB+ card.
DEVICE = os.environ.get("PAGEINDEX_EMB_DEVICE", "cpu").lower()

# ── Cache ───────────────────────────────────────────────────────────────────
CACHE_IDLE_TTL      = _env_int("PAGEINDEX_EMB_TTL", 1800)        # 30 min
CACHE_SWEEP_INTERVAL = _env_int("PAGEINDEX_EMB_SWEEP", 300)      # 5 min
CACHE_MAX_DOCS      = _env_int("PAGEINDEX_EMB_MAX_DOCS", 4)      # LRU cap

# ── Encoding ────────────────────────────────────────────────────────────────
TEXT_BATCH_SIZE  = _env_int("PAGEINDEX_TEXT_BATCH", 16)
IMAGE_BATCH_SIZE = _env_int("PAGEINDEX_IMAGE_BATCH", 8)
MAX_TEXT_CHARS   = _env_int("PAGEINDEX_MAX_TEXT_CHARS", 1200)    # truncate
                                                                  # before
                                                                  # encoding

# ── Re-ranking ──────────────────────────────────────────────────────────────
# How many candidate pages to embed-and-rerank per query. Tree search may
# return 30+ pages across selected_nodes; embedding all of them on CPU is
# costly. Cap to the most relevant.
RERANK_TOP_K = _env_int("PAGEINDEX_RERANK_TOP_K", 12)

# Score blend: ``final = (1 - W) * pageindex_score + W * semantic_score``.
# 0.0 = pure PageIndex (re-ranker is a no-op); 1.0 = pure semantic (PageIndex
# becomes a candidate filter only). 0.40 keeps PageIndex as the dominant
# signal while letting semantic break ties on similar-scoring pages.
SEMANTIC_WEIGHT = _env_float("PAGEINDEX_SEMANTIC_WEIGHT", 0.40)

# Image search fires only when the query carries chart/image cues OR the
# router classified it as ROUTE_CHART. Avoids encoding image queries for
# pure-table questions.
IMAGE_QUERY_WEIGHT = _env_float("PAGEINDEX_IMAGE_QUERY_WEIGHT", 0.50)
