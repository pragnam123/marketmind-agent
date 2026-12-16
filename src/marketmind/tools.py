"""Marketing workflow tool registry with schema definitions and budget guardrails."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from marketmind.memory import BusinessMemoryStore
from marketmind.rag import HybridRAG


@dataclass
class ToolDefinition:
    """JSON-Schema described tool callable by both the agent and MCP server."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[str, dict[str, Any]], dict[str, Any]]


class MarketingToolbox:
    """Stateful tool executor backing RAG search, long-term memory, analytics, and campaign workflows."""

    def __init__(self, db_path: str, rag: HybridRAG, memory: BusinessMemoryStore) -> None:
        self.db_path = db_path
        self.rag = rag
        self.memory = memory
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._tools = self._build_tools()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS campaign_workflows (
                    campaign_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    daily_budget_usd REAL NOT NULL,
                    target_audience TEXT NOT NULL,
                    copy_headline TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def _build_tools(self) -> dict[str, ToolDefinition]:
        return {
            "search_brand_knowledge": ToolDefinition(
                name="search_brand_knowledge",
                description="Hybrid RAG search (vector + BM25 + RRF rerank) over brand docs, product positioning, and playbooks.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query for brand or campaign knowledge."},
                        "top_k": {"type": "integer", "default": 3, "minimum": 1, "maximum": 10},
                    },
                    "required": ["query"],
                },
                handler=self._search_brand_knowledge,
            ),
            "recall_business_memory": ToolDefinition(
                name="recall_business_memory",
                description="Retrieve long-term business context (brand voice, ICP, budget caps, past learnings).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Context topic to recall from memory."},
                    },
                    "required": ["query"],
                },
                handler=self._recall_business_memory,
            ),
            "save_business_memory": ToolDefinition(
                name="save_business_memory",
                description="Persist a new business fact, constraint, or user preference into long-term memory.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "category": {
                            "type": "string",
                            "enum": ["brand_voice", "icp", "constraint", "campaign_outcome", "preference"],
                        },
                        "key": {"type": "string"},
                        "content": {"type": "string"},
                        "importance": {"type": "number", "default": 1.2},
                    },
                    "required": ["category", "key", "content"],
                },
                handler=self._save_business_memory,
            ),
            "analyze_campaign_metrics": ToolDefinition(
                name="analyze_campaign_metrics",
                description="Compute ROAS, CTR, CPA, conversion rate, and actionable optimization recommendations.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "campaign_name": {"type": "string"},
                        "impressions": {"type": "integer", "minimum": 1},
                        "clicks": {"type": "integer", "minimum": 0},
                        "conversions": {"type": "integer", "minimum": 0},
                        "spend_usd": {"type": "number", "minimum": 0.01},
                        "revenue_usd": {"type": "number", "minimum": 0.0},
                    },
                    "required": ["campaign_name", "impressions", "clicks", "conversions", "spend_usd", "revenue_usd"],
                },
                handler=self._analyze_campaign_metrics,
            ),
            "draft_and_schedule_campaign": ToolDefinition(
                name="draft_and_schedule_campaign",
                description="Create a marketing campaign workflow record with budget guardrail enforcement.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "channel": {"type": "string", "enum": ["meta_ads", "google_search", "linkedin", "email"]},
                        "daily_budget_usd": {"type": "number", "minimum": 5.0},
                        "target_audience": {"type": "string"},
                        "copy_headline": {"type": "string"},
                    },
                    "required": ["name", "channel", "daily_budget_usd", "target_audience", "copy_headline"],
                },
                handler=self._draft_and_schedule_campaign,
            ),
        }

    def list_tools(self) -> list[dict[str, Any]]:
        """Return MCP/OpenAI-compatible tool specifications."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "inputSchema": t.input_schema,
            }
            for t in self._tools.values()
        ]

    def openai_tools(self) -> list[dict[str, Any]]:
        """Return OpenAI function-calling schema format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            }
            for t in self._tools.values()
        ]

    def execute(self, tenant_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute a registered tool safely and return structured output."""
        tool = self._tools.get(name)
        if not tool:
            return {"ok": False, "error": f"Unknown tool: {name}"}
        try:
            result = tool.handler(tenant_id, arguments)
            return {"ok": True, "tool": name, "result": result}
        except Exception as exc:
            return {"ok": False, "tool": name, "error": str(exc)}

    def _search_brand_knowledge(self, tenant_id: str, args: dict[str, Any]) -> dict[str, Any]:
        top_k = int(args.get("top_k", 3))
        chunks = self.rag.search(tenant_id=tenant_id, query=args["query"], top_k=top_k)
        return {
            "hits": [
                {
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "content": c.content,
                    "score": c.score,
                    "vector_score": c.vector_score,
                    "bm25_score": c.bm25_score,
                }
                for c in chunks
            ]
        }

    def _recall_business_memory(self, tenant_id: str, args: dict[str, Any]) -> dict[str, Any]:
        items = self.memory.recall(tenant_id=tenant_id, query=args["query"])
        return {
            "memories": [
                {
                    "category": m.category,
                    "key": m.key,
                    "content": m.content,
                    "importance": m.importance,
                }
                for m in items
            ]
        }

    def _save_business_memory(self, tenant_id: str, args: dict[str, Any]) -> dict[str, Any]:
        return self.memory.remember(
            tenant_id=tenant_id,
            category=args["category"],
            key=args["key"],
            content=args["content"],
            importance=float(args.get("importance", 1.2)),
        )

    def _analyze_campaign_metrics(self, tenant_id: str, args: dict[str, Any]) -> dict[str, Any]:
        impr = int(args["impressions"])
        clicks = int(args["clicks"])
        conv = int(args["conversions"])
        spend = float(args["spend_usd"])
        rev = float(args["revenue_usd"])

        ctr = round((clicks / max(1, impr)) * 100, 2)
        cvr = round((conv / max(1, clicks)) * 100, 2) if clicks else 0.0
        cpa = round(spend / conv, 2) if conv else None
        roas = round(rev / max(0.01, spend), 2)

        diagnoses: list[str] = []
        if ctr < 1.0:
            diagnoses.append("Low CTR (<1.0%): test sharper value-prop hooks and audience segmentation.")
        if clicks > 0 and cvr < 2.0:
            diagnoses.append("Low conversion rate (<2.0%): audit landing page message match and CTA friction.")
        if roas < 2.0:
            diagnoses.append("ROAS below 2.0x target: reallocate spend away from underperforming ad sets.")
        if not diagnoses:
            diagnoses.append("Healthy funnel efficiency; candidate for +15-20% incremental budget scaling.")

        return {
            "campaign_name": args["campaign_name"],
            "ctr_percent": ctr,
            "conversion_rate_percent": cvr,
            "cpa_usd": cpa,
            "roas": roas,
            "recommendations": diagnoses,
        }

    def _draft_and_schedule_campaign(self, tenant_id: str, args: dict[str, Any]) -> dict[str, Any]:
        budget = float(args["daily_budget_usd"])
        # Check if tenant has a stored daily budget constraint in long-term memory
        constraints = [
            m for m in self.memory.list_memories(tenant_id)
            if m.category == "constraint" and "budget" in m.key.lower()
        ]
        max_cap = 500.0
        for c in constraints:
            digits = "".join(ch if (ch.isdigit() or ch == ".") else " " for ch in c.content).split()
            for token in digits:
                try:
                    val = float(token)
                    if val >= 10:
                        max_cap = min(max_cap, val)
                        break
                except ValueError:
                    continue

        if budget > max_cap:
            return {
                "scheduled": False,
                "blocked_by_guardrail": True,
                "reason": f"Requested daily budget ${budget:.2f} exceeds tenant cap ${max_cap:.2f}.",
            }

        cid = f"cmp_{uuid.uuid4().hex[:8]}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO campaign_workflows
                (campaign_id, tenant_id, name, channel, daily_budget_usd, target_audience, copy_headline, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    tenant_id,
                    args["name"],
                    args["channel"],
                    budget,
                    args["target_audience"],
                    args["copy_headline"],
                    "scheduled_pending_approval",
                    time.time(),
                ),
            )
        return {
            "scheduled": True,
            "campaign_id": cid,
            "status": "scheduled_pending_approval",
            "daily_budget_usd": budget,
            "channel": args["channel"],
        }

    def list_campaigns(self, tenant_id: str) -> list[dict[str, Any]]:
        """List scheduled campaign workflows for a tenant."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM campaign_workflows WHERE tenant_id = ? ORDER BY created_at DESC",
                (tenant_id,),
            ).fetchall()
        return [dict(r) for r in rows]
