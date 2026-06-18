"""
MCP Server: vector_server
Exposes:
  - semantic_search : dense + rerank retrieval over transit policy docs

CLI flag --build  : build / rebuild the FAISS index from transit_policy.pdf
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBED_DIM,
    FAISS_INDEX_PATH,
    RERANK_TOP_K,
    RETRIEVAL_TOP_K,
    TRANSIT_PDF_PATH,
)
from src.utils.embedder import embed_query, embed_texts, rerank
from src.utils.optional_deps import load_faiss, load_module

mcp_server = load_module("mcp.server", "mcp")
mcp_stdio = load_module("mcp.server.stdio", "mcp")
mcp_types = load_module("mcp.types", "mcp")

Server = mcp_server.Server
stdio_server = mcp_stdio.stdio_server
TextContent = mcp_types.TextContent
Tool = mcp_types.Tool

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Server("vector-server")


# ── Index builder ─────────────────────────────────────────────────────────────

def _is_garbled_extraction(text: str) -> bool:
    """
    Detect Kruti-Dev / custom-font PDF output (e.g. 'Lkk-dk-fu-' instead of Hindi).
    Gazette PDFs often fail pypdf extraction while English lives on scanned pages.
    """
    sample = text[:3000].strip()
    if not sample:
        return True

    lower = sample.lower()
    if any(word in lower for word in ("centimetre", "kilogram", "metro railway", "shall")):
        return False

    # Garbled Hindi font maps produce Latin tokens with braces/semicolons.
    garbled_markers = sample.count(";") + sample.count("{") + sample.count("}")
    if garbled_markers > 8:
        return True

    tokens = sample.split()
    if not tokens:
        return True

    short_tokens = sum(1 for t in tokens if len(t) <= 3)
    return short_tokens / len(tokens) > 0.35


def _extract_pdf_text(pdf_path: Path) -> str:
    """Extract text from PDF; prefer PyMuPDF when installed."""
    try:
        import fitz  # pymupdf

        doc = fitz.open(str(pdf_path))
        pages = [page.get_text().strip() for page in doc]
        return "\n\n".join(page for page in pages if page)
    except ImportError:
        pass

    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(page for page in pages if page)


def _load_document_text(pdf_path: Path) -> str:
    """
    Load indexable text. Bilingual gazette PDFs often yield:
      - page 1: garbled Hindi (custom font encoding)
      - later pages: empty (scanned English images)
    A UTF-8 sidecar (transit_policy.txt) is used when PDF text is unusable.
    """
    sidecar_path = pdf_path.with_suffix(".txt")
    pdf_text = _extract_pdf_text(pdf_path) if pdf_path.exists() else ""

    if sidecar_path.exists():
        sidecar_text = sidecar_path.read_text(encoding="utf-8").strip()
        if _is_garbled_extraction(pdf_text) or not pdf_text.strip():
            logger.warning(
                "PDF extraction unusable (%d chars, garbled=%s); using sidecar: %s",
                len(pdf_text),
                _is_garbled_extraction(pdf_text),
                sidecar_path,
            )
            return sidecar_text
        logger.info("Merging PDF text with sidecar: %s", sidecar_path)
        return f"{pdf_text}\n\n{sidecar_text}".strip()

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if _is_garbled_extraction(pdf_text):
        raise ValueError(
            f"PDF text extraction produced garbled output for {pdf_path}. "
            "Add clean UTF-8 text to data/raw/transit_policy.txt and rebuild."
        )

    return pdf_text


def _chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split by paragraph/section first, then word-overlap for long blocks."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []

    for paragraph in paragraphs:
        words = paragraph.split()
        if len(words) <= size:
            chunks.append(paragraph)
            continue

        start = 0
        while start < len(words):
            end = min(start + size, len(words))
            chunks.append(" ".join(words[start:end]))
            if end >= len(words):
                break
            start += size - overlap

    return chunks or [text.strip()]


def build_index(pdf_path: Path = TRANSIT_PDF_PATH, index_path: Path = FAISS_INDEX_PATH) -> None:
    """Parse PDF/sidecar → chunk → embed → persist FAISS index."""
    if not pdf_path.exists() and not pdf_path.with_suffix(".txt").exists():
        raise FileNotFoundError(
            f"Neither PDF nor sidecar found for {pdf_path}. "
            "Place transit_policy.pdf or transit_policy.txt under data/raw/."
        )

    logger.info("Loading document text from: %s", pdf_path)
    full_text = _load_document_text(pdf_path)

    if not full_text.strip():
        raise ValueError(
            f"No extractable text found for {pdf_path}. "
            "Add clean UTF-8 text to data/raw/transit_policy.txt and rebuild the index."
        )

    chunks = _chunk_text(full_text)
    logger.info("Chunked into %d segments (size=%d, overlap=%d).", len(chunks), CHUNK_SIZE, CHUNK_OVERLAP)

    vectors = embed_texts(chunks).astype("float32")

    faiss = load_faiss()
    index = faiss.IndexFlatIP(EMBED_DIM)   # Inner product on normalised vecs == cosine sim
    index.add(vectors)

    faiss_file = Path(str(index_path) + ".faiss")
    texts_file = Path(str(index_path) + ".texts")
    faiss_file.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(faiss_file))
    with open(texts_file, "w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps({"text": chunk}, ensure_ascii=False) + "\n")

    logger.info("Index saved: %s (%d vectors)", faiss_file, index.ntotal)


# ── MCP tools ─────────────────────────────────────────────────────────────────

@app.list_tools()
async def list_tools() -> list[Tool]:
    """List vector-search tools exposed by this MCP server."""
    return [
        Tool(
            name="semantic_search",
            description=(
                "Two-stage semantic search over transit policy documents. "
                "Returns the most relevant passages after bi-encoder retrieval "
                "and cross-encoder reranking."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural language query."},
                    "top_k": {
                        "type": "integer",
                        "description": f"Max passages to return (default {RERANK_TOP_K}).",
                        "default": RERANK_TOP_K,
                    },
                },
                "required": ["query"],
            },
        )
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Execute an MCP semantic-search tool call."""
    if name != "semantic_search":
        return [TextContent(type="text", text=f"Unknown tool: {name}")]

    query: str = arguments.get("query", "").strip()
    top_k: int = int(arguments.get("top_k", RERANK_TOP_K))

    if not query:
        return [TextContent(type="text", text="Error: 'query' argument is required.")]

    try:
        faiss_file = Path(str(FAISS_INDEX_PATH) + ".faiss")
        texts_file = Path(str(FAISS_INDEX_PATH) + ".texts")

        if not faiss_file.exists():
            return [TextContent(type="text", text="Vector index not built. Run with --build first.")]

        faiss = load_faiss()
        index = faiss.read_index(str(faiss_file))
        with open(texts_file, "r", encoding="utf-8") as fh:
            chunks = [json.loads(line)["text"] for line in fh if line.strip()]

        if index.ntotal != len(chunks):
            raise ValueError(
                f"FAISS/text mismatch: {index.ntotal} vectors but {len(chunks)} chunks. "
                "Rebuild with: python -m src.mcp_servers.vector_server --build"
            )

        query_vec = embed_query(query).reshape(1, -1).astype("float32")
        _, indices = index.search(query_vec, RETRIEVAL_TOP_K)

        candidates = [
            {"text": chunks[i], "chunk_id": int(i)}
            for i in indices[0]
            if 0 <= i < len(chunks)
        ]

        reranked = rerank(query=query, candidates=candidates, top_k=top_k)

        if not reranked:
            return [TextContent(type="text", text="No relevant passages found above threshold.")]

        output = json.dumps(
            [{"chunk_id": p["chunk_id"], "score": p["rerank_score"], "text": p["text"]} for p in reranked],
            indent=2,
        )
        return [TextContent(type="text", text=output)]

    except (RuntimeError, OSError, ValueError) as exc:
        logger.exception("semantic_search failed")
        return [TextContent(type="text", text=f"Error: {exc}")]


async def _serve() -> None:
    """Run the vector MCP server over stdio."""
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vector MCP Server")
    parser.add_argument("--build", action="store_true", help="Build FAISS index from PDF and exit.")
    args = parser.parse_args()

    if args.build:
        build_index()
    else:
        asyncio.run(_serve())
