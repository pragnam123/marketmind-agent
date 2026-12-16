"""Async FastAPI service with SSE streaming, RAG ingestion, memory, and tracing."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from marketmind.agent import MarketMindAgent


class IngestRequest(BaseModel):
    tenant_id: str = "default"
    doc_id: str
    title: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryRequest(BaseModel):
    tenant_id: str = "default"
    category: str
    key: str
    content: str
    importance: float = 1.2


class AgentRunRequest(BaseModel):
    tenant_id: str = "default"
    query: str
    use_cache: bool = True


def create_app(agent: MarketMindAgent | None = None) -> FastAPI:
    """Application factory so tests can inject an isolated temp-DB agent."""
    app = FastAPI(title="MarketMind AI Agent API", version="0.1.0")
    runtime_agent = agent or MarketMindAgent()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "provider": runtime_agent.settings.llm_provider}

    @app.post("/v1/ingest")
    async def ingest_doc(req: IngestRequest) -> dict[str, Any]:
        return runtime_agent.rag.ingest(
            tenant_id=req.tenant_id,
            doc_id=req.doc_id,
            title=req.title,
            content=req.content,
            metadata=req.metadata,
        )

    @app.post("/v1/memory")
    async def save_memory(req: MemoryRequest) -> dict[str, Any]:
        runtime_agent.trace_store.invalidate_tenant(req.tenant_id)
        return runtime_agent.memory.remember(
            tenant_id=req.tenant_id,
            category=req.category,
            key=req.key,
            content=req.content,
            importance=req.importance,
        )

    @app.get("/v1/memory/{tenant_id}")
    async def list_memory(tenant_id: str) -> dict[str, Any]:
        items = runtime_agent.memory.list_memories(tenant_id)
        return {
            "tenant_id": tenant_id,
            "memories": [
                {
                    "category": m.category,
                    "key": m.key,
                    "content": m.content,
                    "importance": m.importance,
                }
                for m in items
            ],
        }

    @app.post("/v1/agent/run")
    async def run_agent(req: AgentRunRequest) -> dict[str, Any]:
        res = runtime_agent.run(tenant_id=req.tenant_id, query=req.query, use_cache=req.use_cache)
        return {
            "answer": res.answer,
            "actions_taken": res.actions_taken,
            "citations": res.citations,
            "memory_used": res.memory_used,
            "trace": res.trace,
        }

    @app.post("/v1/agent/stream")
    async def stream_agent(req: AgentRunRequest) -> StreamingResponse:
        async def event_gen():
            async for evt in runtime_agent.stream(tenant_id=req.tenant_id, query=req.query):
                yield f"event: {evt['event']}\ndata: {json.dumps(evt['data'])}\n\n"

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.get("/v1/traces")
    async def get_traces(limit: int = 20) -> dict[str, Any]:
        return {"traces": runtime_agent.trace_store.list_traces(limit=limit)}

    return app


app = create_app()
