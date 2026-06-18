# Intent-Aware Multi-Agent Search Engine

> **Production-grade RAG + SQL search system built on the Model Context Protocol (MCP).**  
> Routes every query to the right agent automatically — no manual selection needed.

## Screenshots

### RAG Agent - Transit Policy Query

![RAG Agent Output](assets/rag-output.png)
![RAG Agent Output](assets/rag-output(1).png)

### SQL Agent - Chinook Query

![SQL Agent Output](assets/sql-output.png)


```
User Query
    │
    ▼
┌─────────────────────────────┐
│   Intent Router  (Groq LLM) │  ← Zero-shot Pydantic structured output
│   SQL_AGENT | RAG_AGENT      │
└──────────┬──────────────────┘
           │
    ┌──────┴──────┐
    ▼             ▼
SQL Agent      RAG Agent
(Chinook DB)   (Transit Policy)
    │             │
    │      FAISS dense retrieval
    │      + CrossEncoder rerank
    │      (mxbai-rerank-xsmall-v1)
    │             │
    └──────┬──────┘
           ▼
    Groq LLM answer generation
           ▼
    Streamlit UI
```

### Components

| Layer | File | Responsibility |
|---|---|---|
| Orchestrator | `src/main.py` | Ties router + agents together |
| Router | `src/agents/router.py` | Zero-shot intent classification via Groq |
| SQL Agent | `src/agents/sql_agent.py` | Schema-grounded SQL gen → Chinook DB |
| RAG Agent | `src/agents/rag_agent.py` | FAISS retrieval + rerank → grounded answer |
| DB MCP Server | `src/mcp_servers/db_server.py` | MCP tool: `execute_sql`, `get_schema` |
| Vector MCP Server | `src/mcp_servers/vector_server.py` | MCP tool: `semantic_search` |
| DB Fetcher | `src/utils/db_fetcher.py` | Async SQLite with timeout + row-cap |
| Embedder | `src/utils/embedder.py` | Bi-encoder embed + cross-encoder rerank |
| Frontend | `app.py` | Streamlit UI |

---

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/intent-mcp-engine.git
cd intent-mcp-engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure secrets

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

`.env` format:
```
GROQ_API_KEY=gsk_...
```

### 3. Set up data

```bash
# Place the Chinook database:
#   data/processed/chinook.db
# Place transit policy PDF (or .txt sidecar):
#   data/raw/transit_policy.pdf   (or transit_policy.txt)
```

Download Chinook DB: https://github.com/lerocha/chinook-database

### 4. Build the FAISS vector index

```bash
python -m src.mcp_servers.vector_server --build
```

### 5. Run

**Streamlit UI (recommended):**
```bash
streamlit run app.py
```

**CLI — single query:**
```bash
python -m src.main --query "Who are the top 5 artists by sales?"
```

**CLI — interactive REPL:**
```bash
python -m src.main --interactive
```

---

## Deployment on Streamlit Community Cloud

1. Push this repo to GitHub (public or private).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Point to `app.py` in the repo root.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
5. Click **Deploy**. Done.

> **Note:** The FAISS index (`data/processed/*.faiss`) and Chinook DB must be committed to the repo (or mounted via a cloud volume). For large files, use [Git LFS](https://git-lfs.com/).

---

## Example Queries

| Query | Routes to |
|---|---|
| `Who are the top 5 artists by total sales?` | `SQL_AGENT` |
| `List all AC/DC albums` | `SQL_AGENT` |
| `Which customers are from Brazil?` | `SQL_AGENT` |
| `What luggage size is allowed on metro?` | `RAG_AGENT` |
| `Can I carry live animals on the metro?` | `RAG_AGENT` |
| `Which diseases disqualify metro travel?` | `RAG_AGENT` |

---

## Tech Stack

- **LLM inference:** [Groq](https://groq.com/) (`llama3-70b`, `llama3-8b`)
- **Vector search:** [FAISS](https://github.com/facebookresearch/faiss) (IndexFlatIP, cosine sim)
- **Embeddings:** `mixedbread-ai/mxbai-embed-large-v1` (bi-encoder)
- **Reranker:** `mixedbread-ai/mxbai-rerank-xsmall-v1` (cross-encoder, threshold 0.3)
- **DB:** SQLite via `aiosqlite` (Chinook music dataset)
- **Agent protocol:** [MCP](https://modelcontextprotocol.io/) (`mcp>=1.0.0`)
- **Frontend:** [Streamlit](https://streamlit.io/)
- **Validation:** [Pydantic v2](https://docs.pydantic.dev/)

---

## Project Structure

```
intent-mcp-engine/
├── app.py                         # Streamlit frontend (entry point for deploy)
├── data/
│   ├── raw/transit_policy.pdf     # Source document for RAG
│   └── processed/chinook.db       # Chinook music SQLite DB
├── src/
│   ├── config.py
│   ├── main.py                    # Pipeline orchestrator
│   ├── agents/
│   │   ├── router.py              # Intent router
│   │   ├── sql_agent.py
│   │   └── rag_agent.py
│   ├── mcp_servers/
│   │   ├── db_server.py
│   │   └── vector_server.py
│   └── utils/
│       ├── db_fetcher.py
│       ├── embedder.py
│       └── optional_deps.py
├── .streamlit/config.toml         # Dark theme
├── .github/workflows/ci.yml       # Lint + type-check CI
├── requirements.txt
└── .gitignore
```

---

## License

MIT