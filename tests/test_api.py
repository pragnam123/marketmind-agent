"""Integration tests for the FastAPI REST and SSE streaming endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from marketmind.agent import MarketMindAgent
from marketmind.api import create_app
from marketmind.config import Settings


def test_fastapi_endpoints_and_sse_stream(tmp_path: Path) -> None:
    db = str(tmp_path / "api.db")
    agent = MarketMindAgent(settings=Settings(database_path=db, llm_provider="local"))
    client = TestClient(create_app(agent))

    assert client.get("/health").json()["status"] == "ok"

    ingest = client.post(
        "/v1/ingest",
        json={
            "tenant_id": "demo",
            "doc_id": "brand_doc",
            "title": "AI Marketing Playbook",
            "content": "Focus on measurable conversion lift and customer retention.",
        },
    )
    assert ingest.status_code == 200

    mem = client.post(
        "/v1/memory",
        json={
            "tenant_id": "demo",
            "category": "brand_voice",
            "key": "style",
            "content": "Direct and evidence-based",
        },
    )
    assert mem.status_code == 200
    assert len(client.get("/v1/memory/demo").json()["memories"]) == 1

    run = client.post(
        "/v1/agent/run",
        json={
            "tenant_id": "demo",
            "query": "Analyze metrics 20000 500 25 250 1000 and review conversion lift",
            "use_cache": False,
        },
    )
    assert run.status_code == 200
    body = run.json()
    assert body["citations"][0]["doc_id"] == "brand_doc"
    assert body["actions_taken"][0]["result"]["roas"] == 4.0

    with client.stream(
        "POST",
        "/v1/agent/stream",
        json={"tenant_id": "demo", "query": "Check conversion lift playbook"},
    ) as resp:
        assert resp.status_code == 200
        raw_sse = "".join(resp.iter_text())
        assert "event: routing" in raw_sse
        assert "event: done" in raw_sse

    traces = client.get("/v1/traces").json()["traces"]
    assert len(traces) >= 2
