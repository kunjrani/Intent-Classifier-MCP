"""
Zero-shot intent router using Groq + Pydantic structured output.
Classifies every query into: SQL_AGENT | RAG_AGENT
"""

from __future__ import annotations

import json
import logging
from typing import Literal

from pydantic import BaseModel, Field

from src.config import GROQ_API_KEY, GROQ_FAST_MODEL
from src.utils.optional_deps import groq_client

logger = logging.getLogger(__name__)

AgentType = Literal["SQL_AGENT", "RAG_AGENT"]

_ROUTER_SYSTEM_PROMPT = """
You are an intent classification router for a multi-agent search engine.

Available agents:
- SQL_AGENT  : Structured data queries about music, artists, albums, tracks,
               invoices, customers, employees (relational database).
- RAG_AGENT  : Unstructured document queries about transit policies, rules,
               procedures, or any knowledge-base content.

Respond ONLY with a valid JSON object — no explanation, no markdown fences.
Schema:
{
  "agent": "SQL_AGENT" | "RAG_AGENT",
  "confidence": <float 0-1>,
  "reasoning": "<one sentence>"
}
""".strip()


class RouteDecision(BaseModel):
    """Structured routing decision returned by the intent router."""

    agent: AgentType
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


async def route_query(query: str) -> RouteDecision:
    """
    Classify query and return a RouteDecision.
    Uses the fast 8B model to minimise latency on routing.
    """
    client = groq_client(api_key=GROQ_API_KEY)

    response = client.chat.completions.create(
        model=GROQ_FAST_MODEL,
        max_tokens=128,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": _ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": f"Query: {query}"},
        ],
    )

    raw: str = response.choices[0].message.content or "{}"

    try:
        data = json.loads(raw)
        decision = RouteDecision.model_validate(data)
    except (json.JSONDecodeError, ValueError) as exc:
        logger.error("Router parse error: %s | raw=%s", exc, raw[:200])
        raise

    logger.info(
        "Routed '%s' → %s (conf=%.2f): %s",
        query[:80], decision.agent, decision.confidence, decision.reasoning,
    )
    return decision
