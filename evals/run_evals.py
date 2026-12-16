"""Automated evaluation suite measuring RAG recall@k, tool accuracy, guardrails, and latency."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from marketmind.agent import MarketMindAgent
from marketmind.config import Settings


def run_evaluation_suite() -> dict[str, object]:
    """Run deterministic end-to-end eval scenarios on a clean temporary database."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(Path(tmp) / "eval.db")
        agent = MarketMindAgent(settings=Settings(database_path=db_path, llm_provider="local"))

        # Seed brand knowledge base
        docs = [
            (
                "doc_icp",
                "Mid-Market SaaS ICP Playbook",
                "Target Series A-C B2B SaaS VP of Engineering and DevOps leads with 50-500 employees.",
            ),
            (
                "doc_hooks",
                "Q4 Conversion Hooks",
                "Lead with 40% CI/CD build speed gains and zero-downtime Kubernetes rollouts.",
            ),
            (
                "doc_roas",
                "Paid Acquisition Benchmarks",
                "Target minimum 2.0x ROAS on LinkedIn and Google Search; pause ad sets below 1.5x.",
            ),
        ]
        for doc_id, title, content in docs:
            agent.rag.ingest("acme", doc_id, title, content)

        # Seed long-term memory
        agent.memory.remember("acme", "brand_voice", "tone", "Crisp, technical, zero fluff", importance=1.5)
        agent.memory.remember("acme", "constraint", "daily_budget_cap", "Max daily budget is $200", importance=2.0)

        # Eval 1: Hybrid RAG Recall@2
        rag_cases = [
            ("Who is our target ICP for SaaS DevOps?", "doc_icp"),
            ("What conversion messaging hook works best for Q4?", "doc_hooks"),
            ("What is our minimum ROAS benchmark?", "doc_roas"),
        ]
        rag_hits = 0
        for q, expected_doc in rag_cases:
            results = agent.rag.search("acme", q, top_k=2)
            if any(r.doc_id == expected_doc for r in results):
                rag_hits += 1
        recall_at_2 = round(rag_hits / len(rag_cases), 3)

        # Eval 2: Tool Selection + Metrics Analysis
        r_metrics = agent.run(
            "acme",
            "Analyze campaign metrics: 100000 impressions, 1800 clicks, 54 conversions, spend 900, revenue 3600",
            use_cache=False,
        )
        metrics_ok = any(
            a.get("tool") == "analyze_campaign_metrics" and a["result"]["roas"] == 4.0
            for a in r_metrics.actions_taken
        )

        # Eval 3: Budget Guardrail Enforcement ($450 > $200 cap)
        r_guard = agent.run(
            "acme",
            "Launch a LinkedIn campaign with $450 daily budget targeting DevOps leads",
            use_cache=False,
        )
        guardrail_ok = any(
            a.get("tool") == "draft_and_schedule_campaign" and a["result"].get("blocked_by_guardrail") is True
            for a in r_guard.actions_taken
        )

        # Eval 4: Valid Workflow Scheduling ($150 <= $200 cap)
        r_sched = agent.run(
            "acme",
            "Schedule a LinkedIn campaign with $150 daily budget using Q4 conversion hooks",
            use_cache=False,
        )
        schedule_ok = any(
            a.get("tool") == "draft_and_schedule_campaign" and a["result"].get("scheduled") is True
            for a in r_sched.actions_taken
        )

        report = {
            "rag_recall_at_2": recall_at_2,
            "metrics_tool_accurate": metrics_ok,
            "budget_guardrail_enforced": guardrail_ok,
            "workflow_scheduled": schedule_ok,
            "avg_latency_ms": round(
                (
                    r_metrics.trace["total_duration_ms"]
                    + r_guard.trace["total_duration_ms"]
                    + r_sched.trace["total_duration_ms"]
                )
                / 3,
                2,
            ),
            "all_passed": (recall_at_2 == 1.0 and metrics_ok and guardrail_ok and schedule_ok),
        }
        return report


if __name__ == "__main__":
    summary = run_evaluation_suite()
    print(json.dumps(summary, indent=2))
    if not summary["all_passed"]:
        raise SystemExit(1)
