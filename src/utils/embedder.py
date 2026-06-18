"""
Two-stage retrieval utility:
  Stage 1 — Bi-Encoder dense embedding (mxbai-embed-large-v1)
  Stage 2 — Cross-Encoder reranking  (mxbai-rerank-xsmall-v1)
"""

# pylint: disable=import-error

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any

import numpy as np  # pylint: disable=unused-import

from src.config import (
    EMBED_MODEL_NAME,
    RERANK_MODEL_NAME,
    RERANK_THRESHOLD,
    RERANK_TOP_K,
)
from src.utils.optional_deps import load_module

logger = logging.getLogger(__name__)

# Sentence Transformers uses the PyTorch backend here. Disabling TensorFlow avoids
# unrelated Keras 3 compatibility errors when TensorFlow is installed globally.
os.environ.setdefault("USE_TF", "0")


# ── Singleton loaders (cached for process lifetime) ───────────────────────────

@lru_cache(maxsize=1)
def _get_bi_encoder() -> Any:
    logger.info("Loading bi-encoder: %s", EMBED_MODEL_NAME)
    module = load_module("sentence_transformers", "sentence-transformers")
    return module.SentenceTransformer(EMBED_MODEL_NAME)


@lru_cache(maxsize=1)
def _get_cross_encoder() -> Any:
    logger.info("Loading cross-encoder: %s", RERANK_MODEL_NAME)
    module = load_module("sentence_transformers", "sentence-transformers")
    return module.CrossEncoder(RERANK_MODEL_NAME)


# ── Public API ────────────────────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Returns L2-normalised dense vectors, shape (N, EMBED_DIM).
    Raises ValueError if texts is empty.
    """
    if not texts:
        raise ValueError("embed_texts received an empty list.")
    model = _get_bi_encoder()
    vectors: np.ndarray = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32,
    )
    return vectors


def embed_query(query: str) -> np.ndarray:
    """Single query embedding, shape (EMBED_DIM,)."""
    return embed_texts([query])[0]


def rerank(
    query: str,
    candidates: list[dict],          # each dict must have key "text"
    top_k: int = RERANK_TOP_K,
    threshold: float = RERANK_THRESHOLD,
) -> list[dict]:
    """
    Cross-encoder reranker.

    Args:
        query:      User query string.
        candidates: List of dicts with at minimum {"text": str, ...}.
        top_k:      Max results to return after filtering.
        threshold:  Minimum relevance score (0-1). Below this = rejected.

    Returns:
        Filtered & sorted list of candidate dicts, each augmented with
        a ``rerank_score`` float key.
    """
    if not candidates:
        return []

    encoder = _get_cross_encoder()
    pairs = [(query, c["text"]) for c in candidates]

    try:
        raw_scores: list[float] = encoder.predict(pairs, show_progress_bar=False).tolist()
    except Exception as exc:
        logger.error("Cross-encoder prediction failed: %s", exc)
        raise

    scored: list[dict] = []
    for candidate, score in zip(candidates, raw_scores):
        scored.append({**candidate, "rerank_score": round(score, 4)})

    scored.sort(key=lambda x: x["rerank_score"], reverse=True)

    filtered = [candidate for candidate in scored if candidate["rerank_score"] >= threshold]
    return (filtered or scored)[:top_k]
