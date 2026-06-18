# Intent-Aware SQL + RAG Multi-Agent Search

Most AI search tools force users to choose between structured data lookup and document retrieval. This system eliminates that choice entirely.

A single natural language query is automatically classified by a zero-shot intent router (Groq LLaMA3) and dispatched to one of two purpose-built agents:


SQL Agent — generates safe, schema-grounded SELECT statements and executes them against a live SQLite database, then returns a human-readable summary.
RAG Agent — performs two-stage semantic retrieval (bi-encoder dense search → cross-encoder reranking) over policy documents, with a strict relevance threshold to eliminate hallucinations.


No configuration. No manual selection. The system decides.

## What This Serves

This project demonstrates a working multi-agent search system with two different knowledge sources:

| Query type | Routed agent | Source |
|---|---|---|
| Music, artists, albums, customers, invoices | `SQL_AGENT` | Chinook SQLite database |
| Metro luggage, prohibited items, policy rules | `RAG_AGENT` | Transit policy text / FAISS index |

Example queries:

```text
Which countries have the most customers?
Who are the top 5 artists by sales?
What is the notification about carriage of goods?
What materials are prohibited in metro rail?
```

## Screenshots

### Streamlit Interface

<img src="assets/streamlit-home.png" width="850" alt="Streamlit interface">

### RAG Agent - Transit Policy Query

<img src="assets/rag-output.png" width="850" alt="RAG agent output">

### SQL Agent - Chinook Query

<img src="assets/sql-output.png" width="850" alt="SQL agent output">

## Architecture Flow

┌─────────────────────────────────────┐
                        │         User Query (natural language) │
                        └──────────────────┬──────────────────┘
                                           │
                                           ▼
                        ┌─────────────────────────────────────┐
                        │      Intent Router  (Groq LLaMA3-8B) │
                        │   Pydantic structured output          │
                        │   → agent + confidence + reasoning    │
                        └──────────┬───────────────────────────┘
                                   │
                   ┌───────────────┴──────────────────┐
                   │                                  │
                   ▼                                  ▼
    ┌──────────────────────────┐      ┌───────────────────────────────┐
    │        SQL_AGENT         │      │           RAG_AGENT           │
    │                          │      │                               │
    │  1. Fetch live schema    │      │  1. Bi-encoder embed query    │
    │  2. LLaMA3-70B generates │      │     (mxbai-embed-large-v1)    │
    │     safe SELECT SQL      │      │  2. FAISS IndexFlatIP search  │
    │  3. Read-only guard      │      │     top-K candidates          │
    │  4. aiosqlite execution  │      │  3. Cross-encoder reranking   │
    │  5. LLaMA3-70B summarise │      │     (mxbai-rerank-xsmall-v1)  │
    │                          │      │  4. Hard threshold: score≥0.3 │
    │  Source: Chinook SQLite  │      │  5. Grounded answer gen       │
    └──────────────────────────┘      └───────────────────────────────┘
                   │                                  │
                   └───────────────┬──────────────────┘
                                   │
                                   ▼
                        ┌─────────────────────────────────────┐
                        │    Streamlit UI                      │
                        │  Agent · Confidence · Reasoning      │
                        │  Answer · SQL / Passages             │
                        └─────────────────────────────────────┘

## Project Structure

```text
Intent_classifier/
|-- app.py                         # Streamlit frontend
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- .pylintrc
|-- .streamlit/
|   `-- config.toml                # Streamlit theme/config
|-- .github/
|   `-- workflows/
|       `-- ci.yml                 # GitHub Actions CI
|-- assets/
|   |-- streamlit-home.png
|   |-- rag-output.png
|   `-- sql-output.png
|-- data/
|   |-- raw/
|   |   `-- transit_policy.txt     # Clean text used by RAG
|   `-- processed/
|       |-- chinook.db.sqlite      # Chinook SQLite database
|       |-- faiss_index.faiss      # Built FAISS vector index
|       `-- faiss_index.texts      # Chunk text mapped to FAISS vectors
`-- src/
    |-- main.py                    # Orchestrator
    |-- config.py                  # Paths and model settings
    |-- agents/
    |   |-- router.py
    |   |-- sql_agent.py
    |   `-- rag_agent.py
    |-- mcp_servers/
    |   |-- db_server.py
    |   `-- vector_server.py
    `-- utils/
        |-- db_fetcher.py
        |-- embedder.py
        `-- optional_deps.py
```

## How To Run Locally

### 1. Clone The Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### 2. Create A Virtual Environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add Groq API Key

Create a local `.env` file:

```env
GROQ_API_KEY=gsk_your_key_here
```


### 5. Verify Data Files

The repo is expected to include these demo-ready files:

```text
data/processed/chinook.db.sqlite
data/processed/faiss_index.faiss
data/processed/faiss_index.texts
data/raw/transit_policy.txt
```

If `transit_policy.txt` is edited, rebuild the FAISS index:

```bash
python -m src.mcp_servers.vector_server --build
```

### 6. Run The Streamlit App

```bash
streamlit run app.py
```

Open the URL shown in the terminal, usually:

```text
http://localhost:8501
```

## CLI Usage

Single query:

```bash
python -m src.main --query "Which countries have the most customers?"
```

Interactive mode:

```bash
python -m src.main --interactive
```

## Technologies Used

- Python
- Streamlit
- Groq API
- FAISS
- Sentence Transformers
- CrossEncoder reranking
- SQLite
- aiosqlite
- Pydantic
- GitHub Actions

