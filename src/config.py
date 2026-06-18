"""
Centralized configuration — Groq backend edition.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Project Root ──────────────────────────────────────────────────────────────
ROOT_DIR: Path = Path(__file__).resolve().parent.parent

# ── Data Paths ────────────────────────────────────────────────────────────────
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"

CHINOOK_DB_PATH: Path = PROCESSED_DIR / "chinook.db.sqlite"
TRANSIT_PDF_PATH: Path = RAW_DIR / "transit_policy.pdf"
FAISS_INDEX_PATH: Path = PROCESSED_DIR / "faiss_index"

# ── Groq ──────────────────────────────────────────────────────────────────────
GROQ_API_KEY: str = os.environ.get("GROQ_API_KEY", "")
GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"

# Model tiers — swap freely, all are free on Groq
GROQ_FAST_MODEL: str = "llama-3.1-8b-instant"      # router, summaries
GROQ_SMART_MODEL: str = "llama-3.3-70b-versatile"  # SQL gen, RAG answers

# ── Embedding & Reranking (local, no API cost) ────────────────────────────────
EMBED_MODEL_NAME: str = "mixedbread-ai/mxbai-embed-large-v1"
EMBED_DIM: int = 1024
RERANK_MODEL_NAME: str = "mixedbread-ai/mxbai-rerank-xsmall-v1"
RERANK_THRESHOLD: float = 0.3
RERANK_TOP_K: int = 5

# ── Retrieval ─────────────────────────────────────────────────────────────────
RETRIEVAL_TOP_K: int = 10
CHUNK_SIZE: int = 512
CHUNK_OVERLAP: int = 64

# ── SQL Agent ─────────────────────────────────────────────────────────────────
SQL_MAX_ROWS: int = 50
SQL_TIMEOUT_SEC: int = 10

# ── MCP Servers ───────────────────────────────────────────────────────────────
DB_SERVER_HOST: str = "127.0.0.1"
DB_SERVER_PORT: int = 8001
VECTOR_SERVER_HOST: str = "127.0.0.1"
VECTOR_SERVER_PORT: int = 8002
