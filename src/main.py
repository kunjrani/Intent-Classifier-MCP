"""
Intent-Aware Multi-Agent Search Engine — Orchestrator
Usage:
    python -m src.main --query "Who are the top 5 artists by sales?"
    python -m src.main --interactive
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from src.agents import rag_agent, sql_agent
from src.agents.router import route_query

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


async def handle_query(query: str) -> dict:
    """
    Full pipeline:
      1. Route query → SQL_AGENT | RAG_AGENT
      2. Dispatch to the appropriate agent
      3. Return unified result dict
    """
    logger.info("Incoming query: %s", query)

    decision = await route_query(query)
    logger.info("Router → %s (conf=%.2f)", decision.agent, decision.confidence)

    if decision.agent == "SQL_AGENT":
        result = await sql_agent.run(query)
    else:
        result = await rag_agent.run(query)

    result["routing"] = {
        "agent": decision.agent,
        "confidence": decision.confidence,
        "reasoning": decision.reasoning,
    }
    return result


def _print_result(result: dict) -> None:
    routing = result.get("routing", {})
    print("\n" + "═" * 60)
    print(f"  Agent      : {routing.get('agent', 'N/A')}")
    print(f"  Confidence : {routing.get('confidence', 0):.2f}")
    print(f"  Reasoning  : {routing.get('reasoning', '')}")
    print("─" * 60)
    print(f"  Answer:\n\n  {result.get('answer', '')}\n")

    if result.get("agent") == "SQL_AGENT":
        print(f"  SQL: {result.get('sql', '')}")
        print(f"  Rows returned: {result.get('row_count', 0)}")
        if result.get("truncated"):
            print("  ⚠ Results were truncated to the row cap.")

    if result.get("agent") == "RAG_AGENT":
        passages = result.get("passages", [])
        print(f"  Passages used: {len(passages)}")
        for p in passages:
            print(f"    [{p['chunk_id']}] score={p['rerank_score']:.3f}  {p['text'][:80]}…")

    print("═" * 60 + "\n")


async def interactive_loop() -> None:
    print("Intent-Aware Multi-Agent Search Engine")
    print("Type 'exit' or Ctrl-C to quit.\n")
    while True:
        try:
            query = input("Query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break
        try:
            result = await handle_query(query)
            _print_result(result)
        except Exception as exc:
            logger.error("Pipeline error: %s", exc, exc_info=True)
            print(f"  ✗ Error: {exc}\n")


async def _main(args: argparse.Namespace) -> None:
    if args.interactive:
        await interactive_loop()
    elif args.query:
        result = await handle_query(args.query)
        if args.json:
            print(json.dumps(result, indent=2, default=str))
        else:
            _print_result(result)
    else:
        print("Provide --query or --interactive. Use --help for usage.")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Intent-Aware Multi-Agent Search Engine")
    parser.add_argument("--query", "-q", type=str, help="Single query to process.")
    parser.add_argument("--interactive", "-i", action="store_true", help="Launch interactive REPL.")
    parser.add_argument("--json", action="store_true", help="Output raw JSON (single-query mode).")
    asyncio.run(_main(parser.parse_args()))