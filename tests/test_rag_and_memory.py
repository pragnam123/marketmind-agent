"""Tests for Hybrid RAG (vector + BM25 + RRF) and token-budgeted long-term memory."""

from pathlib import Path

from marketmind.memory import BusinessMemoryStore
from marketmind.rag import HybridRAG


def test_hybrid_rag_retrieval_ranks_relevant_doc_first(tmp_path: Path) -> None:
    db = str(tmp_path / "rag.db")
    rag = HybridRAG(db_path=db)
    rag.ingest("t1", "d1", "Email Deliverability Guide", "Use DKIM, SPF, and DMARC for transactional email.")
    rag.ingest("t1", "d2", "Paid Search ROAS Playbook", "Pause keywords with ROAS below 1.8x and scale winners.")
    rag.ingest("t1", "d3", "Kubernetes Deployment Notes", "Configure liveness probes and autoscaling policies.")

    hits = rag.search("t1", "How should we optimize Paid Search ROAS?", top_k=2)
    assert len(hits) == 2
    assert hits[0].doc_id == "d2"
    assert hits[0].bm25_score > 0


def test_long_term_memory_respects_token_budget(tmp_path: Path) -> None:
    db = str(tmp_path / "mem.db")
    mem = BusinessMemoryStore(db_path=db)
    for i in range(6):
        mem.remember(
            tenant_id="t1",
            category="campaign_outcome",
            key=f"note_{i}",
            content="Detailed marketing campaign retrospective and conversion funnel metrics " * 5,
            importance=1.0 + i * 0.1,
        )

    recalled = mem.recall("t1", "marketing campaign conversion metrics", max_tokens=120, top_k=6)
    assert 1 <= len(recalled) < 6
