"""
RAG Agent — two-stage retrieval (FAISS + cross-encoder) → Groq answer generation.
"""

from __future__ import annotations

import logging
import json
from pathlib import Path
from typing import Any

from src.config import (
    FAISS_INDEX_PATH,
    GROQ_API_KEY,
    GROQ_SMART_MODEL,
    RERANK_TOP_K,
    RETRIEVAL_TOP_K,
)
from src.utils.embedder import embed_query, rerank
from src.utils.optional_deps import groq_client, load_faiss

logger = logging.getLogger(__name__)

_RAG_SYSTEM_PROMPT = """
You are a precise document Q&A assistant.
Answer using ONLY the provided context passages.
If the context lacks sufficient information, say:
"The available documents do not contain enough information to answer this question."
Never fabricate facts. Cite passage numbers when referencing evidence.
""".strip()


def _load_index(index_path: Path) -> tuple[Any, list[str]]:
    faiss_file = Path(str(index_path) + ".faiss")
    texts_file = Path(str(index_path) + ".texts")

    if not faiss_file.exists():
        raise FileNotFoundError(
            f"FAISS index not found: {faiss_file}\n"
            "Run: python -m src.mcp_servers.vector_server --build"
        )

    faiss = load_faiss()
    index = faiss.read_index(str(faiss_file))
    with open(texts_file, "r", encoding="utf-8") as fh:
        chunks = [json.loads(line)["text"] for line in fh if line.strip()]

    logger.info("FAISS index loaded: %d vectors, %d chunks.", index.ntotal, len(chunks))
    if index.ntotal != len(chunks):
        raise ValueError(
            f"FAISS/text mismatch: {index.ntotal} vectors but {len(chunks)} chunks. "
            "Rebuild with: python -m src.mcp_servers.vector_server --build"
        )
    return index, chunks


async def run(query: str) -> dict[str, Any]:
    """
    Pipeline:
      1. FAISS dense retrieval (top RETRIEVAL_TOP_K)
      2. Cross-encoder rerank + threshold filter
      3. Groq (70B) grounded answer generation
    """
    # ── Stage 1: Dense retrieval ──────────────────────────────────────────────
    index, chunks = _load_index(FAISS_INDEX_PATH)
    query_vec = embed_query(query).reshape(1, -1).astype("float32")
    _, indices = index.search(query_vec, RETRIEVAL_TOP_K)

    candidates = [
        {"text": chunks[i], "chunk_id": int(i)}
        for i in indices[0]
        if 0 <= i < len(chunks)
    ]
    logger.info("Dense retrieval: %d candidates.", len(candidates))

    # ── Stage 2: Cross-encoder rerank ─────────────────────────────────────────
    reranked = rerank(query=query, candidates=candidates, top_k=RERANK_TOP_K)

    if not reranked:
        return {
            "agent": "RAG_AGENT",
            "passages": [],
            "answer": "No sufficiently relevant passages found in the transit policy documents.",
        }

    logger.info("%d passages passed rerank threshold.", len(reranked))

    # ── Stage 3: Grounded generation ──────────────────────────────────────────
    context_block = "\n\n".join(
        f"[Passage {i + 1}] (score={p['rerank_score']:.3f})\n{p['text']}"
        for i, p in enumerate(reranked)
    )

    client = groq_client(api_key=GROQ_API_KEY)

    response = client.chat.completions.create(
        model=GROQ_SMART_MODEL,
        max_tokens=512,
        temperature=0.2,
        messages=[
            {"role": "system", "content": _RAG_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context_block}\n\nQuestion: {query}",
            },
        ],
    )

    answer = (response.choices[0].message.content or "").strip()

    return {
        "agent": "RAG_AGENT",
        "passages": reranked,
        "answer": answer,
    }
