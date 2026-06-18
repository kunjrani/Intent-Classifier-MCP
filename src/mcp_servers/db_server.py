"""
MCP Server: db_server
Exposes two MCP tools to any MCP-compatible client:
  - execute_sql : run a read-only SQL query on Chinook DB
  - get_schema  : retrieve the full DB schema string
"""

from __future__ import annotations

import asyncio
import logging

# pylint: disable=invalid-name

from src.utils.db_fetcher import execute_query, get_schema
from src.utils.optional_deps import load_module

mcp_server = load_module("mcp.server", "mcp")  # pylint: disable=import-error
mcp_stdio = load_module("mcp.server.stdio", "mcp")  # pylint: disable=import-error
mcp_types = load_module("mcp.types", "mcp")  # pylint: disable=import-error

Server = mcp_server.Server
stdio_server = mcp_stdio.stdio_server
TextContent = mcp_types.TextContent
Tool = mcp_types.Tool

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Server("db-server")


@app.list_tools()
async def list_tools() -> list[Tool]:
    """List SQL tools exposed by this MCP server."""
    return [
        Tool(
            name="execute_sql",
            description=(
                "Execute a read-only SQLite SELECT query against the Chinook "
                "music database. Returns columns, rows, and whether results "
                "were truncated."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "A valid SQLite SELECT statement.",
                    }
                },
                "required": ["sql"],
            },
        ),
        Tool(
            name="get_schema",
            description="Returns the full Chinook database schema (tables + columns).",
            inputSchema={"type": "object", "properties": {}, "required": []},
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Execute an MCP tool call and return text content."""
    try:
        if name == "execute_sql":
            sql = arguments.get("sql", "").strip()
            if not sql:
                return [TextContent(type="text", text="Error: 'sql' argument is required.")]
            result = await execute_query(sql)
            output = (
                f"Columns: {result['columns']}\n"
                f"Rows ({result['row_count']}): {result['rows']}\n"
                f"Truncated: {result['truncated']}"
            )
            return [TextContent(type="text", text=output)]

        if name == "get_schema":
            schema = await get_schema()
            return [TextContent(type="text", text=schema)]

        return [TextContent(type="text", text=f"Unknown tool: {name}")]

    except FileNotFoundError as exc:
        logger.error("DB not found: %s", exc)
        return [TextContent(type="text", text=f"Error: {exc}")]
    except ValueError as exc:
        logger.warning("Rejected query: %s", exc)
        return [TextContent(type="text", text=f"Rejected: {exc}")]
    except (RuntimeError, OSError, asyncio.TimeoutError) as exc:
        logger.exception("Unexpected error in call_tool")
        return [TextContent(type="text", text=f"Internal error: {exc}")]


async def main() -> None:
    """Run the database MCP server over stdio."""
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
