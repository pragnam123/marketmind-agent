"""Stateful multi-step AI Marketing & Intelligence Agent.

Implements:
- Context engineering (token-budgeted long-term memory + hybrid RAG retrieval)
- Model routing ("fast" vs "reasoning" tier based on task complexity)
- ReAct tool-calling loop with step & cost guardrails
- OpenAI provider, plus a rule-based local planner used by default
- Async event/token streaming for SSE endpoints
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from marketmind.config import Settings, get_settings
from marketmind.memory import BusinessMemoryStore
from marketmind.observability import (
    AgentTrace,
    TraceStore,
    estimate_cost_usd,
    estimate_tokens,
)
from marketmind.rag import HybridRAG
from marketmind.tools import MarketingToolbox


@dataclass
class AgentResponse:
    """Structured final output of an agent run."""

    answer: str
    actions_taken: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    memory_used: list[dict[str, Any]] = field(default_factory=list)
    trace: dict[str, Any] = field(default_factory=dict)


def route_model_tier(query: str) -> str:
    """Route simple queries to fast/cheap models and multi-step planning/analytics to reasoning models."""
    q = query.lower()
    complex_signals = [
        "launch", "campaign", "schedule", "strategy", "analyze", "roas",
        "budget", "compare", "multi", "workflow", "plan", "optimize",
    ]
    hits = sum(1 for s in complex_signals if s in q)
    return "reasoning" if (hits >= 2 or len(q) > 140) else "fast"


class MarketMindAgent:
    """Core orchestrator combining Memory, Hybrid RAG, Tools, Routing, and Observability."""

    def __init__(
        self,
        settings: Settings | None = None,
        rag: HybridRAG | None = None,
        memory: BusinessMemoryStore | None = None,
        toolbox: MarketingToolbox | None = None,
        trace_store: TraceStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.rag = rag or HybridRAG(
            db_path=self.settings.database_path,
            embedding_dim=self.settings.embedding_dim,
            openai_api_key=self.settings.openai_api_key,
        )
        self.memory = memory or BusinessMemoryStore(
            db_path=self.settings.database_path,
            embedding_dim=self.settings.embedding_dim,
        )
        self.toolbox = toolbox or MarketingToolbox(
            db_path=self.settings.database_path,
            rag=self.rag,
            memory=self.memory,
        )
        self.trace_store = trace_store or TraceStore()

    def _select_model_name(self, tier: str) -> str:
        if self.settings.llm_provider == "openai" and self.settings.openai_api_key:
            return self.settings.reasoning_model if tier == "reasoning" else self.settings.fast_model
        return f"local-{tier}"

    def _assemble_context(
        self,
        tenant_id: str,
        query: str,
        trace: AgentTrace,
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        """Context engineering: pack memory + RAG citations inside a strict token budget."""
        t0 = time.perf_counter()
        memories = self.memory.recall(
            tenant_id=tenant_id,
            query=query,
            max_tokens=self.settings.max_context_tokens // 3,
        )
        trace.add_span("recall_long_term_memory", "memory", t0, count=len(memories))

        t1 = time.perf_counter()
        rag_hits = self.rag.search(tenant_id=tenant_id, query=query, top_k=4)
        trace.add_span("hybrid_rag_search", "rag", t1, count=len(rag_hits))

        mem_dicts = [
            {"category": m.category, "key": m.key, "content": m.content}
            for m in memories
        ]
        rag_dicts = [
            {"doc_id": r.doc_id, "title": r.title, "content": r.content, "score": r.score}
            for r in rag_hits
        ]

        sections = ["=== BUSINESS MEMORY ==="]
        for m in mem_dicts:
            sections.append(f"- [{m['category']}:{m['key']}] {m['content']}")
        sections.append("\n=== BRAND KNOWLEDGE (HYBRID RAG) ===")
        for r in rag_dicts:
            sections.append(f"- [{r['doc_id']}] {r['title']}: {r['content']}")

        context_text = "\n".join(sections)
        return context_text, mem_dicts, rag_dicts

    def _call_openai_step(
        self,
        model: str,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": messages,
            "tools": self.toolbox.openai_tools(),
            "tool_choice": "auto",
            "temperature": 0.2,
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.settings.openai_api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _run_local_plan(
        self,
        tenant_id: str,
        query: str,
        memories: list[dict[str, Any]],
        rag_hits: list[dict[str, Any]],
        trace: AgentTrace,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Deterministic multi-step tool-calling planner for offline/test mode."""
        q = query.lower()
        actions: list[dict[str, Any]] = []

        # 1. Remember preference/constraint if user states one
        remember_match = re.search(r"(?:remember|note that|our cap is|max budget is)\s+(.+)", query, re.I)
        if remember_match:
            t0 = time.perf_counter()
            fact = remember_match.group(1).strip().rstrip(".")
            is_budget = "budget" in fact.lower() or "$" in fact
            res = self.toolbox.execute(
                tenant_id,
                "save_business_memory",
                {
                    "category": "constraint" if is_budget else "preference",
                    "key": "daily_budget_cap" if is_budget else "user_note",
                    "content": fact,
                    "importance": 1.8 if is_budget else 1.2,
                },
            )
            trace.add_span("tool:save_business_memory", "tool", t0, ok=res.get("ok"))
            actions.append(res)
            self.trace_store.invalidate_tenant(tenant_id)

        # 2. Analyze metrics if numbers or ROAS/CTR/analyze are requested
        if any(w in q for w in ["roas", "ctr", "cpa", "metrics", "performance", "analyze"]):
            nums = [float(x.replace(",", "")) for x in re.findall(r"\b\d+(?:,\d+)*(?:\.\d+)?\b", query)]
            if len(nums) >= 5:
                t0 = time.perf_counter()
                res = self.toolbox.execute(
                    tenant_id,
                    "analyze_campaign_metrics",
                    {
                        "campaign_name": "Q4 Growth Campaign",
                        "impressions": int(nums[0]),
                        "clicks": int(nums[1]),
                        "conversions": int(nums[2]),
                        "spend_usd": float(nums[3]),
                        "revenue_usd": float(nums[4]),
                    },
                )
                trace.add_span("tool:analyze_campaign_metrics", "tool", t0, ok=res.get("ok"))
                actions.append(res)

        # 3. Draft & schedule campaign workflow if requested
        if any(w in q for w in ["launch", "schedule", "create campaign", "draft campaign"]):
            budget_m = re.search(r"\$?\s*(\d+(?:\.\d+)?)\s*(?:/day|per day|daily|budget)", q)
            if not budget_m:
                budget_m = re.search(r"\$(\d+(?:\.\d+)?)", q)
            budget = float(budget_m.group(1)) if budget_m else 150.0
            channel = (
                "linkedin" if "linkedin" in q else
                "google_search" if "google" in q else
                "email" if "email" in q else
                "meta_ads"
            )
            brand_voice = next((m["content"] for m in memories if m["category"] == "brand_voice"), "Clear, data-backed")
            icp = next((m["content"] for m in memories if m["category"] == "icp"), "B2B growth teams")
            headline = f"{rag_hits[0]['title']} — Built for {icp[:40]}" if rag_hits else "Scale Growth with Verified Results"

            t0 = time.perf_counter()
            res = self.toolbox.execute(
                tenant_id,
                "draft_and_schedule_campaign",
                {
                    "name": f"Agent Workflow - {channel.upper()}",
                    "channel": channel,
                    "daily_budget_usd": budget,
                    "target_audience": icp,
                    "copy_headline": f"{headline} ({brand_voice[:30]})",
                },
            )
            trace.add_span("tool:draft_and_schedule_campaign", "tool", t0, ok=res.get("ok"))
            actions.append(res)

        # Build grounded final answer
        parts: list[str] = []
        if memories:
            parts.append(
                "Business Context Applied: "
                + "; ".join(f"{m['key']}={m['content']}" for m in memories[:3])
            )
        if rag_hits:
            parts.append(
                "Grounded Brand Knowledge: "
                + "; ".join(f"[{r['doc_id']}] {r['title']}" for r in rag_hits[:2])
            )
        for act in actions:
            tool_name = act.get("tool", "tool")
            result = act.get("result", {})
            if tool_name == "analyze_campaign_metrics":
                parts.append(
                    f"Campaign Metrics: CTR={result['ctr_percent']}%, "
                    f"CVR={result['conversion_rate_percent']}%, "
                    f"CPA=${result['cpa_usd']}, ROAS={result['roas']}x. "
                    f"Next Step: {result['recommendations'][0]}"
                )
            elif tool_name == "draft_and_schedule_campaign":
                if result.get("blocked_by_guardrail"):
                    parts.append(f"Guardrail Triggered: {result['reason']}")
                else:
                    parts.append(
                        f"Campaign Scheduled: {result['campaign_id']} on {result['channel']} "
                        f"(${result['daily_budget_usd']:.2f}/day, status={result['status']})."
                    )
            elif tool_name == "save_business_memory":
                parts.append(f"Memory Updated: saved {result['category']}:{result['key']}.")

        if not parts:
            parts.append(
                "I checked your business memory and knowledge base, and I'm ready to analyze metrics, "
                "draft campaigns, or search playbooks."
            )

        answer = "\n".join(parts)
        return answer, actions

    def run(self, tenant_id: str, query: str, use_cache: bool = True) -> AgentResponse:
        """Execute a synchronous stateful agent turn with full tracing and budget guards."""
        run_start = time.perf_counter()
        tier = route_model_tier(query)
        model_name = self._select_model_name(tier)
        trace = AgentTrace(tenant_id=tenant_id, query=query, model_tier=tier, model_name=model_name)

        c_key = self.trace_store.cache_key(tenant_id, query, model_name)
        if use_cache:
            cached = self.trace_store.get_cached(c_key)
            if cached is not None:
                trace.cache_hit = True
                trace.total_duration_ms = round((time.perf_counter() - run_start) * 1000, 2)
                self.trace_store.record(trace)
                return AgentResponse(
                    answer=cached["answer"],
                    actions_taken=cached["actions_taken"],
                    citations=cached["citations"],
                    memory_used=cached["memory_used"],
                    trace=trace.to_dict(),
                )

        context_text, mem_dicts, rag_dicts = self._assemble_context(tenant_id, query, trace)
        actions: list[dict[str, Any]] = []
        answer = ""

        if self.settings.llm_provider == "openai" and self.settings.openai_api_key:
            messages: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": (
                        "You are MarketMind AI, an autonomous marketing intelligence agent. "
                        "Use the business context and tools accurately, obey budget constraints, and cite doc_ids.\n\n"
                        + context_text
                    ),
                },
                {"role": "user", "content": query},
            ]
            for step in range(self.settings.max_step_budget):
                if trace.estimated_cost_usd >= self.settings.max_cost_usd_per_run:
                    answer = "Stopped: per-run cost budget guardrail reached."
                    break
                t_llm = time.perf_counter()
                resp = self._call_openai_step(model_name, messages)
                usage = resp.get("usage", {})
                in_tok = int(usage.get("prompt_tokens", estimate_tokens(json.dumps(messages))))
                out_tok = int(usage.get("completion_tokens", 120))
                trace.input_tokens += in_tok
                trace.output_tokens += out_tok
                trace.estimated_cost_usd = round(
                    trace.estimated_cost_usd + estimate_cost_usd(model_name, in_tok, out_tok),
                    6,
                )
                trace.add_span(f"llm_step_{step + 1}", "llm", t_llm, model=model_name)

                msg = resp["choices"][0]["message"]
                messages.append(msg)
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    answer = msg.get("content", "")
                    break

                for tc in tool_calls:
                    fn_name = tc["function"]["name"]
                    fn_args = json.loads(tc["function"]["arguments"] or "{}")
                    t_tool = time.perf_counter()
                    tool_out = self.toolbox.execute(tenant_id, fn_name, fn_args)
                    trace.add_span(f"tool:{fn_name}", "tool", t_tool, ok=tool_out.get("ok"))
                    actions.append(tool_out)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps(tool_out),
                        }
                    )
        else:
            t_local = time.perf_counter()
            answer, actions = self._run_local_plan(tenant_id, query, mem_dicts, rag_dicts, trace)
            trace.input_tokens = estimate_tokens(context_text + query)
            trace.output_tokens = estimate_tokens(answer)
            trace.estimated_cost_usd = estimate_cost_usd(model_name, trace.input_tokens, trace.output_tokens)
            trace.add_span("local_planner", "llm", t_local, steps=max(1, len(actions)))

        trace.total_duration_ms = round((time.perf_counter() - run_start) * 1000, 2)
        self.trace_store.record(trace)

        payload = {
            "answer": answer,
            "actions_taken": actions,
            "citations": [{"doc_id": r["doc_id"], "title": r["title"], "score": r["score"]} for r in rag_dicts],
            "memory_used": mem_dicts,
        }
        if use_cache and not actions:
            self.trace_store.set_cached(c_key, payload)

        return AgentResponse(
            answer=payload["answer"],
            actions_taken=payload["actions_taken"],
            citations=payload["citations"],
            memory_used=payload["memory_used"],
            trace=trace.to_dict(),
        )

    async def stream(self, tenant_id: str, query: str) -> AsyncIterator[dict[str, Any]]:
        """Yield structured streaming events (context, tool actions, tokens, trace)."""
        yield {"event": "routing", "data": {"tier": route_model_tier(query)}}
        response = await asyncio.to_thread(self.run, tenant_id, query, False)
        for act in response.actions_taken:
            yield {"event": "tool_result", "data": act}
        for word in response.answer.split(" "):
            yield {"event": "token", "data": {"text": word + " "}}
            await asyncio.sleep(0)
        yield {
            "event": "done",
            "data": {
                "citations": response.citations,
                "memory_used": response.memory_used,
                "trace": response.trace,
            },
        }
