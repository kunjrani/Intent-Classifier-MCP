"""
SQL Agent — schema-grounded SQL generation via Groq → execute on Chinook DB.
"""

from __future__ import annotations

import logging
from typing import Any

from src.config import GROQ_API_KEY, GROQ_SMART_MODEL, SQL_MAX_ROWS
from src.utils.db_fetcher import execute_query, get_schema
from src.utils.optional_deps import groq_client

logger = logging.getLogger(__name__)

_SQL_SYSTEM_PROMPT = """
You are a precise SQLite query generator for the Chinook music database.

Rules:
1. Output ONLY a single valid SQLite SELECT statement — no explanation, no markdown.
2. Never use INSERT, UPDATE, DELETE, DROP, ALTER, or any mutating operation.
3. Always LIMIT results to {max_rows} rows unless the user asks for aggregates.
4. Use exact table/column names from the schema below.

Schema:
{schema}
""".strip()

_SUMMARY_SYSTEM_PROMPT = """
You are a data analyst. Write a concise 1-3 sentence factual answer
using ONLY the SQL results provided. Do not invent data.
""".strip()


async def run(query: str) -> dict[str, Any]:
    """
    Pipeline:
      1. Fetch live schema → inject into prompt
      2. Groq (70B) generates SELECT statement
      3. Execute on SQLite
      4. Groq (8B fast) writes NL summary
    """
    schema = await get_schema()
    client = groq_client(api_key=GROQ_API_KEY)

    # ── Step 1: Generate SQL ──────────────────────────────────────────────────
    sql_resp = client.chat.completions.create(
        model=GROQ_SMART_MODEL,
        max_tokens=512,
        temperature=0.0,
        messages=[
            {
                "role": "system",
                "content": _SQL_SYSTEM_PROMPT.format(schema=schema, max_rows=SQL_MAX_ROWS),
            },
            {"role": "user", "content": query},
        ],
    )

    sql_text: str = (sql_resp.choices[0].message.content or "").strip().strip("`").strip()

    # Strip accidental markdown fences like ```sql ... ```
    if sql_text.startswith("sql"):
        sql_text = sql_text[3:].strip()

    if not sql_text.upper().startswith("SELECT"):
        logger.error("Non-SELECT SQL returned: %s", sql_text[:200])
        raise ValueError(f"Unsafe SQL generated: {sql_text[:200]}")

    logger.info("Generated SQL: %s", sql_text[:200])

    # ── Step 2: Execute ───────────────────────────────────────────────────────
    db_result = await execute_query(sql_text)

    # ── Step 3: Summarise ─────────────────────────────────────────────────────
    summary_prompt = (
        f"User asked: {query}\n\n"
        f"SQL: {sql_text}\n\n"
        f"Columns: {db_result['columns']}\n"
        f"Rows ({db_result['row_count']}): {db_result['rows']}"
    )

    sum_resp = client.chat.completions.create(
        model=GROQ_SMART_MODEL,
        max_tokens=300,
        temperature=0.3,
        messages=[
            {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": summary_prompt},
        ],
    )

    answer = (sum_resp.choices[0].message.content or "").strip()

    return {
        "agent": "SQL_AGENT",
        "sql": sql_text,
        **db_result,
        "answer": answer,
    }
