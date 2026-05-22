"""LangGraph ReAct agent powered by an Auxen dedicated LLM endpoint.

The agent has three tools (`web_search` is a stub, `get_time` and
`calculator` are real). The model is pointed at an Auxen instance via
ChatOpenAI's `base_url` override since Auxen exposes OpenAI's wire
format on every instance.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Annotated, TypedDict

import httpx
from langchain.tools import tool
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent


@tool
def get_time(timezone: str = "UTC") -> str:
    """Return the current time in the requested IANA timezone."""
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo(timezone)).isoformat()
    except Exception:
        return datetime.utcnow().isoformat() + "Z (UTC fallback)"


@tool
def calculator(expression: str) -> str:
    """Evaluate a simple arithmetic expression. Only +, -, *, /, parens, digits, and decimals."""
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return "rejected: expression contains disallowed characters"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307 - sandboxed
    except Exception as exc:
        return f"error: {exc}"


@tool
def web_search(query: str) -> str:
    """Stub web search. Replace with a real provider (Tavily, Brave, etc.) in production."""
    return f"(web_search is a stub) Imagine top results for: {query!r}"


def build_agent():
    base_url = os.environ.get("AUXEN_API_BASE")
    api_key = os.environ.get("AUXEN_API_KEY")
    model_name = os.environ.get("AUXEN_MODEL", "llama-3.1-8b")
    if not base_url or not api_key:
        raise RuntimeError(
            "Auxen credentials missing. Set AUXEN_API_BASE and AUXEN_API_KEY "
            "(get them from https://auxen.ai)."
        )
    llm = ChatOpenAI(
        model=model_name,
        base_url=base_url,
        api_key=api_key,
    )
    return create_react_agent(
        llm,
        tools=[get_time, calculator, web_search],
        checkpointer=MemorySaver(),
    )
