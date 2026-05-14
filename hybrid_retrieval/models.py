"""Singleton holders for the embedding models.

Why singletons: BGE-M3 weights are ~1.1 GB, CLIP-ViT-B/32 ~150 MB. Loading
costs ~5-15 s on first use. We hold one instance per process so corpus-mode
queries (parallel doc workers) and api_server requests share the model.

Thread safety: ``SentenceTransformer.encode`` is GIL-friendly but not
thread-safe with concurrent ``.encode`` calls when batched on GPU. We wrap
encoding in a lock per model. Embedding I/O is the bottleneck anyway.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from hybrid_retrieval import config
from hybrid_retrieval.deps import HYBRID_AVAILABLE, MISSING_DEPS


class _LazyModel:
    """One-shot singleton with thread-safe initialization."""

    _instance: "_LazyModel | None" = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._encode_lock = threading.Lock()

    @classmethod
    def get(cls) -> "_LazyModel":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
                cls._instance._load()
        return cls._instance

    def _load(self) -> None:  # pragma: no cover — overridden
        raise NotImplementedError


class TextEmbedder(_LazyModel):
    """BGE-M3 dense text embeddings."""

    _instance = None  # per-class singleton (overrides parent)
    _lock = threading.Lock()

    def __init__(self) -> None:
        super().__init__()
        self.model: Any = None
        self.dim = config.TEXT_DIM
        self.model_name = config.TEXT_MODEL

    def _load(self) -> None:
        if not HYBRID_AVAILABLE:
            raise RuntimeError(
                f"Hybrid retrieval requires {MISSING_DEPS}. "
                f"Install with: pip install -r hybrid_retrieval/requirements.txt"
            )
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415
        self.model = SentenceTransformer(self.model_name, device=config.DEVICE)
        # Probe true dim once — bge-m3 dense is 1024, but if a user swaps to
        # bge-base-en-v1.5 (768) we don't want to silently mis-shape.
        probe = self.model.encode(["probe"], convert_to_numpy=True)
        self.dim = int(probe.shape[1])

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        with self._encode_lock:
            arr = self.model.encode(
                texts,
                batch_size=config.TEXT_BATCH_SIZE,
                convert_to_numpy=True,
                normalize_embeddings=True,   # cosine sim via inner product
                show_progress_bar=False,
            )
        return arr.astype("float32", copy=False)


class ImageEmbedder(_LazyModel):
    """CLIP — both image and text encoder. Same vector space, so a text
    query can search the image index directly."""

    _instance = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        super().__init__()
        self.model: Any = None
        self.dim = config.IMAGE_DIM
        self.model_name = config.IMAGE_MODEL

    def _load(self) -> None:
        if not HYBRID_AVAILABLE:
            raise RuntimeError(
                f"Hybrid retrieval requires {MISSING_DEPS}. "
                f"Install with: pip install -r hybrid_retrieval/requirements.txt"
            )
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415
        self.model = SentenceTransformer(self.model_name, device=config.DEVICE)
        # CLIP-ViT-B/32 → 512; CLIP-ViT-L/14 → 768.
        probe = self.model.encode(["probe"], convert_to_numpy=True)
        self.dim = int(probe.shape[1])

    def encode_text(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        with self._encode_lock:
            arr = self.model.encode(
                texts,
                batch_size=config.TEXT_BATCH_SIZE,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return arr.astype("float32", copy=False)

    def encode_images(self, paths: list[str]) -> np.ndarray:
        if not paths:
            return np.zeros((0, self.dim), dtype="float32")
        from PIL import Image  # noqa: PLC0415
        images: list[Any] = []
        kept: list[int] = []
        for i, p in enumerate(paths):
            try:
                images.append(Image.open(p).convert("RGB"))
                kept.append(i)
            except Exception:
                continue
        if not images:
            return np.zeros((0, self.dim), dtype="float32")
        with self._encode_lock:
            arr = self.model.encode(
                images,
                batch_size=config.IMAGE_BATCH_SIZE,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        # Caller may want kept indices to align with the input ``paths``;
        # for now we just return the encoded subset and document the loss.
        # When all images load, len(arr) == len(paths) and the indices match.
        return arr.astype("float32", copy=False)
