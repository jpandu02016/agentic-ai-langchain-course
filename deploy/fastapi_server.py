"""Session 4 - Deployment option A: your own FastAPI service around the graph.

Install extras first:   pip install -e ".[serve]"
Run:                    uvicorn deploy.fastapi_server:app --reload --port 8000
Try:                    open http://localhost:8000/docs
"""
from __future__ import annotations

import json
import uuid

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from course.app.graph import build_graph

# One graph for the whole process. InMemorySaver loses history on restart:
# in production use a database checkpointer (for example langgraph-checkpoint-postgres).
graph = build_graph(checkpointer=InMemorySaver())

app = FastAPI(title="Northwind Support API", version="1.0.0")


class ChatRequest(BaseModel):
    message: str
    thread_id: str | None = None   # send the same id again to continue a conversation


class ChatResponse(BaseModel):
    thread_id: str
    topic: str
    answer: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    thread_id = request.thread_id or str(uuid.uuid4())
    result = await graph.ainvoke(
        {"messages": [{"role": "user", "content": request.message}]},
        {"configurable": {"thread_id": thread_id}},
    )
    return ChatResponse(thread_id=thread_id, topic=result["topic"], answer=result["messages"][-1].text)


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    """Server-Sent Events: the browser receives 'data: {...}' lines as tokens are produced."""
    thread_id = request.thread_id or str(uuid.uuid4())

    async def events():
        yield f"data: {json.dumps({'thread_id': thread_id})}\n\n"
        async for _namespace, (token, meta) in graph.astream(
            {"messages": [{"role": "user", "content": request.message}]},
            {"configurable": {"thread_id": thread_id}},
            stream_mode="messages",
            subgraphs=True,   # also stream tokens from the specialist agents INSIDE our nodes
        ):
            # "model" is the LLM node inside each specialist agent; skip the router and tool output
            if meta.get("langgraph_node") == "model" and token.type == "AIMessageChunk" and token.text:
                yield f"data: {json.dumps({'token': token.text})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
