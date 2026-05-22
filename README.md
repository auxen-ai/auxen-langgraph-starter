# Auxen LangGraph Starter

A LangGraph ReAct agent wired to your own [Auxen](https://auxen.ai) dedicated LLM endpoint, served via FastAPI. Out of the box the agent has three tools (`get_time`, `calculator`, `web_search` stub) and persists conversation state in-memory with a thread ID.

## What this is

- **LangGraph's [`create_react_agent`](https://langchain-ai.github.io/langgraph/reference/prebuilt/#langgraph.prebuilt.chat_agent_executor.create_react_agent)** loop with tool-binding
- **`MemorySaver` checkpointer** so multi-turn conversations work per `thread_id`
- **FastAPI** server exposing `POST /invoke`
- **`ChatOpenAI(base_url=...)`** pointed at your Auxen instance — no Auxen-specific LangChain package needed

## Quickstart

1. Provision an Auxen instance at [auxen.ai](https://auxen.ai). You will be issued:
   - A per-instance **base URL** of the form `https://api.auxen.ai/v1/inst_xxx/v1`
   - A per-instance **API key** prefixed `auxk_`
2. Clone or "Use this template" on GitHub:
   ```bash
   git clone https://github.com/auxen-ai/auxen-langgraph-starter.git
   cd auxen-langgraph-starter
   ```
3. Install with [uv](https://docs.astral.sh/uv/) (recommended) or pip:
   ```bash
   uv sync
   ```
4. Copy `.env.example` to `.env` and fill in your Auxen credentials:
   ```bash
   cp .env.example .env
   ```
5. Run the server:
   ```bash
   uv run uvicorn agent.server:app --reload
   ```
6. Try it:
   ```bash
   curl -X POST http://127.0.0.1:8000/invoke \
     -H 'Content-Type: application/json' \
     -d '{"messages":[{"role":"user","content":"What is 17 * 23?"}]}'
   ```

## Endpoints

| Method | Path        | Description                                                              |
| ------ | ----------- | ------------------------------------------------------------------------ |
| GET    | `/health`   | Returns `{status, error}` — `status="error"` if Auxen env vars missing   |
| POST   | `/invoke`   | Runs the ReAct loop, returns final assistant text + tool-call summary    |

Request body:

```json
{
  "messages": [{"role": "user", "content": "What time is it in Tokyo?"}],
  "thread_id": "default"
}
```

The `thread_id` namespaces conversation memory inside the `MemorySaver` checkpointer — reuse the same id across requests to maintain context.

## Built-in tools

- **`get_time(timezone)`** — Real. Returns the current time in an IANA timezone.
- **`calculator(expression)`** — Real. Evaluates a sandboxed arithmetic expression.
- **`web_search(query)`** — Stub. Replace with [Tavily](https://docs.tavily.com/), [Brave Search](https://api.search.brave.com/), or your own search provider in production.

## Configure the model

Default is `llama-3.1-8b`. Tool-calling-trained models work best — Auxen catalog tool-callers:

- `llama-3.1-8b`, `llama-3.1-70b`
- `qwen2.5-7b`, `qwen2.5-14b`, `qwen2.5-32b`
- `mistral-nemo-12b`, `mixtral-8x7b`
- `command-r-7b`

Set `AUXEN_MODEL` to match the model your instance is provisioned to serve.

## How it works

```python
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

llm = ChatOpenAI(
    model="llama-3.1-8b",
    base_url=os.environ["AUXEN_API_BASE"],
    api_key=os.environ["AUXEN_API_KEY"],
)

agent = create_react_agent(
    llm,
    tools=[get_time, calculator, web_search],
    checkpointer=MemorySaver(),
)
```

`create_react_agent` is the LangGraph prebuilt that bundles the standard ReAct loop (reason → call tool → observe → repeat) with state checkpointing. Auxen is invisible to LangGraph — it just sees an OpenAI-shaped chat model.

## Deploy

Any Python host works — Fly.io, Render, Railway, AWS App Runner, your own box. For production:

- Swap `MemorySaver` for a persistent checkpointer ([Postgres](https://langchain-ai.github.io/langgraph/reference/checkpoints/#langgraph.checkpoint.postgres.PostgresSaver), [Redis](https://langchain-ai.github.io/langgraph/reference/checkpoints/#langgraph.checkpoint.redis.RedisSaver))
- Replace `web_search` with a real provider
- Add auth in front of `/invoke`

## Pricing

Auxen bills per-minute of dedicated GPU runtime, not per token. See [auxen.ai/pricing](https://auxen.ai/pricing).

## License

MIT
