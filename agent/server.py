"""FastAPI server exposing the LangGraph ReAct agent over HTTP."""

from __future__ import annotations

from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from agent.graph import build_agent

load_dotenv()

app = FastAPI(title="Auxen LangGraph Agent")

try:
    AGENT = build_agent()
except RuntimeError as exc:
    AGENT = None
    _BOOT_ERROR = str(exc)
else:
    _BOOT_ERROR = None


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class InvokeRequest(BaseModel):
    messages: list[ChatMessage]
    thread_id: str = "default"


def _to_lc(messages: list[ChatMessage]):
    cls_map = {
        "system": SystemMessage,
        "user": HumanMessage,
        "assistant": AIMessage,
    }
    return [cls_map[m.role](content=m.content) for m in messages]


@app.get("/health")
async def health() -> dict[str, object]:
    return {"status": "ok" if AGENT else "error", "error": _BOOT_ERROR}


@app.post("/invoke")
async def invoke(req: InvokeRequest) -> dict[str, object]:
    if AGENT is None:
        raise HTTPException(status_code=500, detail=_BOOT_ERROR)
    state = await AGENT.ainvoke(
        {"messages": _to_lc(req.messages)},
        config={"configurable": {"thread_id": req.thread_id}},
    )
    final_messages = state.get("messages", [])
    final_text = ""
    for msg in reversed(final_messages):
        if getattr(msg, "type", None) == "ai" and msg.content:
            final_text = str(msg.content)
            break
    return {
        "content": final_text,
        "message_count": len(final_messages),
        "tool_calls_seen": sum(
            1 for m in final_messages if getattr(m, "tool_calls", None)
        ),
    }
