"""
Async SQLite helper targeting the Chinook database.
Provides safe query execution with timeout, row cap, and schema introspection.
"""

# pylint: disable=import-error

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import aiosqlite

from src.config import CHINOOK_DB_PATH, SQL_MAX_ROWS, SQL_TIMEOUT_SEC

logger = logging.getLogger(__name__)


async def execute_query(
    sql: str,
    db_path: Path = CHINOOK_DB_PATH,
    max_rows: int = SQL_MAX_ROWS,
    timeout: int = SQL_TIMEOUT_SEC,
) -> dict[str, Any]:
    """
    Execute a read-only SQL query against the Chinook SQLite database.

    Returns:
        {
            "columns": list[str],
            "rows": list[list[Any]],
            "row_count": int,
            "truncated": bool
        }

    Raises:
        FileNotFoundError: if db_path does not exist.
        ValueError: if sql contains mutating statements.
        asyncio.TimeoutError: if query exceeds timeout.
        aiosqlite.Error: on DB-level failures.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    _guard_readonly(sql)

    async def _run() -> dict[str, Any]:
        async with aiosqlite.connect(db_path) as conn:
            conn.row_factory = aiosqlite.Row
            async with conn.execute(sql) as cursor:
                raw_rows = await cursor.fetchmany(max_rows + 1)
                truncated = len(raw_rows) > max_rows
                rows = raw_rows[:max_rows]
                columns: list[str] = (
                    [desc[0] for desc in cursor.description]
                    if cursor.description
                    else []
                )
                return {
                    "columns": columns,
                    "rows": [list(row) for row in rows],
                    "row_count": len(rows),
                    "truncated": truncated,
                }

    try:
        result = await asyncio.wait_for(_run(), timeout=timeout)
        logger.debug(
            "Query returned %d rows (truncated=%s)",
            result["row_count"],
            result["truncated"],
        )
        return result
    except asyncio.TimeoutError:
        logger.error("SQL query timed out after %ds: %.120s", timeout, sql)
        raise
    except aiosqlite.Error as exc:
        logger.error("SQLite error: %s | Query: %.120s", exc, sql)
        raise


async def get_schema(db_path: Path = CHINOOK_DB_PATH) -> str:
    """
    Return a compact schema string listing all tables and their columns.
    Used to ground the SQL-generation LLM prompt.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    async with aiosqlite.connect(db_path) as conn:
        async with conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;"
        ) as cur:
            tables = [row[0] for row in await cur.fetchall()]

        schema_parts: list[str] = []
        for table in tables:
            async with conn.execute(f"PRAGMA table_info({table});") as cur:
                cols = [f"{row[1]} {row[2]}" for row in await cur.fetchall()]
            schema_parts.append(f"TABLE {table} ({', '.join(cols)})")

    return "\n".join(schema_parts)


_MUTATING_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "TRUNCATE",
}


def _guard_readonly(sql: str) -> None:
    first_token = sql.strip().split()[0].upper() if sql.strip() else ""
    if first_token in _MUTATING_KEYWORDS:
        raise ValueError(f"Mutating SQL statement rejected: {first_token}")
