"""
Intent-Aware Multi-Agent Search Engine — Streamlit Frontend
Wraps src/main.py::handle_query() without touching the backend architecture.

Run locally:
    streamlit run app.py

Deploy: push to GitHub → connect repo on share.streamlit.io
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# ── Path bootstrap (allows running from repo root without `python -m`) ────────
ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Intent-Aware Multi-Agent Search",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Lazy import after path is set ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Warming up agents…")
def _import_pipeline():
    """Import heavy ML deps once and cache for session lifetime."""
    from src.main import handle_query  # noqa: PLC0415
    return handle_query


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ System Info")
    st.markdown(
        """
        **Architecture**
        - 🔀 Zero-shot Intent Router (Groq)
        - 🗄️ SQL Agent → Chinook DB (SQLite)
        - 📄 RAG Agent → Transit Policy (FAISS + CrossEncoder)

        **Routing Logic**
        | Query type | Agent |
        |---|---|
        | Music / artists / invoices | `SQL_AGENT` |
        | Transit rules / policies | `RAG_AGENT` |

        ---
        **Example queries**
        ```
        Who are the top 5 artists by sales?
        Can I carry pets on the metro?
        List all albums by AC/DC.
        What luggage size is allowed?
        ```
        """
    )
    st.divider()
    st.caption("Powered by Groq · FAISS · SQLite · MCP")


# ── Main UI ───────────────────────────────────────────────────────────────────
st.title("🔍 Intent-Aware Multi-Agent Search Engine")
st.caption("Routes your query automatically to the SQL or RAG agent.")

query = st.text_input(
    label="Enter your query",
    placeholder="e.g. 'Top 5 artists by revenue' or 'What items are prohibited on metro?'",
    label_visibility="collapsed",
)

run_btn = st.button("Search", type="primary", use_container_width=False)

if run_btn and query.strip():
    handle_query = _import_pipeline()

    with st.spinner("Routing and executing…"):
        try:
            result: dict = asyncio.run(handle_query(query.strip()))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Pipeline error: {exc}")
            st.stop()

    routing = result.get("routing", {})
    agent = routing.get("agent", "N/A")
    confidence = routing.get("confidence", 0.0)
    reasoning = routing.get("reasoning", "")

    # ── Routing metadata ──────────────────────────────────────────────────────
    st.divider()
    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        st.metric("Agent", agent.replace("_", " "))
    with col2:
        st.metric("Confidence", f"{confidence:.0%}")
    with col3:
        st.info(f"**Routing rationale:** {reasoning}")

    # ── Answer ────────────────────────────────────────────────────────────────
    st.subheader("💬 Answer")
    st.markdown(result.get("answer", "_No answer returned._"))

    # ── Agent-specific details ─────────────────────────────────────────────────
    if agent == "SQL_AGENT":
        st.subheader("🗄️ SQL Details")

        with st.expander("Generated SQL", expanded=True):
            st.code(result.get("sql", ""), language="sql")

        rows = result.get("rows", [])
        columns = result.get("columns", [])
        row_count = result.get("row_count", 0)

        if rows and columns:
            df = pd.DataFrame(rows, columns=columns)
            st.dataframe(df, use_container_width=True)
            caption = f"{row_count} row(s) returned"
            if result.get("truncated"):
                caption += " ⚠️ (results truncated to row cap)"
            st.caption(caption)

    elif agent == "RAG_AGENT":
        passages = result.get("passages", [])
        st.subheader(f"📄 Retrieved Passages ({len(passages)})")

        if passages:
            for i, p in enumerate(passages, 1):
                score = p.get("rerank_score", 0.0)
                score_color = "green" if score >= 0.6 else "orange" if score >= 0.3 else "red"
                with st.expander(
                    f"Passage {i} — score: {score:.3f}  |  chunk #{p.get('chunk_id', '?')}",
                    expanded=(i == 1),
                ):
                    st.markdown(
                        f"<span style='color:{score_color}'>●</span> **Relevance score:** `{score:.4f}`",
                        unsafe_allow_html=True,
                    )
                    st.write(p.get("text", ""))
        else:
            st.warning("No passages passed the rerank threshold.")

elif run_btn and not query.strip():
    st.warning("Please enter a query before searching.")