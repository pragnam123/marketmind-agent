"""Tests for MarketMindAgent orchestration, budget guardrails, MCP server, and evals."""

import asyncio
import json
from pathlib import Path

from evals.run_evals import run_evaluation_suite
from marketmind.agent import MarketMindAgent, route_model_tier
from marketmind.config import Settings
from marketmind.mcp_server import MCPServer


def test_model_routing() -> None:
    assert route_model_tier("What is our brand tone?") == "fast"
    assert route_model_tier("Analyze campaign ROAS and launch a LinkedIn budget workflow") == "reasoning"


def test_agent_memory_guardrail_and_cache(tmp_path: Path) -> None:
    db = str(tmp_path / "agent.db")
    agent = MarketMindAgent(settings=Settings(database_path=db, llm_provider="local"))
    agent.rag.ingest("brand1", "playbook", "LinkedIn Growth Playbook", "Focus on engineering velocity.")

    # Save budget cap via natural language tool call
    r1 = agent.run("brand1", "Remember our max budget is $180 daily budget", use_cache=False)
    assert any(a["tool"] == "save_business_memory" and a["ok"] for a in r1.actions_taken)

    # Attempt exceeding budget cap -> blocked by guardrail
    r2 = agent.run("brand1", "Launch a LinkedIn campaign with $300 daily budget", use_cache=False)
    assert any(
        a["tool"] == "draft_and_schedule_campaign" and a["result"].get("blocked_by_guardrail") is True
        for a in r2.actions_taken
    )

    # Valid budget -> scheduled
    r3 = agent.run("brand1", "Schedule a LinkedIn campaign with $120 daily budget", use_cache=False)
    assert any(
        a["tool"] == "draft_and_schedule_campaign" and a["result"].get("scheduled") is True
        for a in r3.actions_taken
    )
    assert len(agent.toolbox.list_campaigns("brand1")) == 1

    # Query-only path uses cache on second call
    r4 = agent.run("brand1", "Summarize engineering velocity playbook", use_cache=True)
    r5 = agent.run("brand1", "Summarize engineering velocity playbook", use_cache=True)
    assert r4.trace["cache_hit"] is False
    assert r5.trace["cache_hit"] is True


def test_agent_async_stream(tmp_path: Path) -> None:
    db = str(tmp_path / "stream.db")
    agent = MarketMindAgent(settings=Settings(database_path=db, llm_provider="local"))

    async def collect() -> list[dict]:
        events = []
        async for evt in agent.stream("brand1", "Analyze metrics 10000 200 10 500 1500"):
            events.append(evt)
        return events

    events = asyncio.run(collect())
    kinds = [e["event"] for e in events]
    assert "routing" in kinds
    assert "tool_result" in kinds
    assert "token" in kinds
    assert kinds[-1] == "done"


def test_mcp_server_protocol(tmp_path: Path) -> None:
    db = str(tmp_path / "mcp.db")
    agent = MarketMindAgent(settings=Settings(database_path=db, llm_provider="local"))
    server = MCPServer(toolbox=agent.toolbox)

    init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp["result"]["serverInfo"]["name"] == "marketmind-mcp"

    list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"search_brand_knowledge", "analyze_campaign_metrics", "draft_and_schedule_campaign"} <= tool_names

    call_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "analyze_campaign_metrics",
                "arguments": {
                    "tenant_id": "t_mcp",
                    "campaign_name": "Test",
                    "impressions": 50000,
                    "clicks": 1000,
                    "conversions": 40,
                    "spend_usd": 400,
                    "revenue_usd": 1600,
                },
            },
        }
    )
    assert call_resp["result"]["isError"] is False
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload["result"]["roas"] == 4.0


def test_eval_suite_passes() -> None:
    report = run_evaluation_suite()
    assert report["all_passed"] is True
