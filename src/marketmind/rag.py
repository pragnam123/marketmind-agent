"""Hybrid RAG engine: dense vector search + BM25 lexical search + RRF reranking.

Stores chunks in SQLite, so it needs no setup.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import time
import urllib.request
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used for BM25 and hashed embeddings."""
    return TOKEN_RE.findall((text or "").lower())


def embed_text_local(text: str, dim: int = 128) -> list[float]:
    """Deterministic L2-normalized hashed unigram+bigram embedding.

    Enables full vector similarity search offline without external API keys.
    """
    tokens = tokenize(text)
    if not tokens:
        return [0.0] * dim

    vec = [0.0] * dim
    grams = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    for gram in grams:
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        weight = 1.3 if "_" in gram else 1.0
        vec[idx] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        return vec
    return [round(v / norm, 6) for v in vec]


def embed_text_openai(text: str, api_key: str, model: str = "text-embedding-3-small") -> list[float]:
    """Optional cloud embedding via OpenAI Embeddings API."""
    req = urllib.request.Request(
        "https://api.openai.com/v1/embeddings",
        data=json.dumps({"input": text, "model": model}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
        return payload["data"][0]["embedding"]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


@dataclass
class RetrievedChunk:
    """Single ranked document chunk returned by HybridRAG."""

    doc_id: str
    title: str
    content: str
    score: float
    vector_score: float
    bm25_score: float
    metadata: dict[str, Any]


class HybridRAG:
    """SQLite-backed Hybrid RAG with BM25 + Vector + Reciprocal Rank Fusion + Reranking."""

    def __init__(self, db_path: str, embedding_dim: int = 128, openai_api_key: str = "") -> None:
        self.db_path = db_path
        self.embedding_dim = embedding_dim
        self.openai_api_key = openai_api_key
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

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
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    UNIQUE(tenant_id, doc_id)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_rag_tenant ON rag_chunks(tenant_id)")

    def _embed(self, text: str) -> list[float]:
        if self.openai_api_key and os.getenv("USE_CLOUD_EMBEDDINGS", "0") == "1":
            try:
                return embed_text_openai(text, self.openai_api_key)
            except Exception:
                pass
        return embed_text_local(text, dim=self.embedding_dim)

    def ingest(
        self,
        tenant_id: str,
        doc_id: str,
        title: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Upsert a document chunk and its embedding into the store."""
        meta = metadata or {}
        emb = self._embed(f"{title}\n{content}")
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO rag_chunks (tenant_id, doc_id, title, content, metadata_json, embedding_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, doc_id) DO UPDATE SET
                    title = excluded.title,
                    content = excluded.content,
                    metadata_json = excluded.metadata_json,
                    embedding_json = excluded.embedding_json,
                    created_at = excluded.created_at
                """,
                (tenant_id, doc_id, title, content, json.dumps(meta), json.dumps(emb), now),
            )
        return {"tenant_id": tenant_id, "doc_id": doc_id, "title": title, "dim": len(emb)}

    def search(self, tenant_id: str, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Run hybrid vector + BM25 search, fuse via RRF, and rerank."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, title, content, metadata_json, embedding_json FROM rag_chunks WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchall()

        if not rows:
            return []

        q_tokens = tokenize(query)
        q_emb = self._embed(query)

        # Prepare corpus stats for BM25
        docs_tokens = [tokenize(f"{r['title']} {r['content']}") for r in rows]
        n_docs = len(rows)
        avg_dl = sum(len(dt) for dt in docs_tokens) / max(1, n_docs)
        df: Counter[str] = Counter()
        for dt in docs_tokens:
            for term in set(dt):
                df[term] += 1

        k1, b = 1.5, 0.75
        scored: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            dt = docs_tokens[idx]
            tf = Counter(dt)
            dl = len(dt)
            bm25 = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                idf = math.log(1 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                denom = tf[qt] + k1 * (1 - b + b * (dl / max(1.0, avg_dl)))
                bm25 += idf * ((tf[qt] * (k1 + 1)) / max(1e-9, denom))

            emb = json.loads(row["embedding_json"])
            v_sim = cosine_similarity(q_emb, emb) if len(emb) == len(q_emb) else 0.0
            scored.append(
                {
                    "doc_id": row["doc_id"],
                    "title": row["title"],
                    "content": row["content"],
                    "metadata": json.loads(row["metadata_json"]),
                    "bm25": bm25,
                    "vec": v_sim,
                }
            )

        # Rank separately by vector and BM25, then fuse with Reciprocal Rank Fusion (RRF)
        vec_ranked = sorted(range(len(scored)), key=lambda i: scored[i]["vec"], reverse=True)
        bm25_ranked = sorted(range(len(scored)), key=lambda i: scored[i]["bm25"], reverse=True)

        rrf_k = 60.0
        rrf_scores = [0.0] * len(scored)
        for rank, idx in enumerate(vec_ranked, start=1):
            rrf_scores[idx] += 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(bm25_ranked, start=1):
            if scored[idx]["bm25"] > 0:
                rrf_scores[idx] += 1.0 / (rrf_k + rank)

        # Lightweight reranker: title match boost + exact term coverage
        q_set = set(q_tokens)
        results: list[RetrievedChunk] = []
        for idx, item in enumerate(scored):
            title_tokens = set(tokenize(item["title"]))
            doc_tokens = set(docs_tokens[idx])
            coverage = len(q_set & doc_tokens) / max(1, len(q_set))
            title_overlap = len(q_set & title_tokens) / max(1, len(q_set))
            rerank_score = (
                rrf_scores[idx] * 25.0
                + max(0.0, item["vec"]) * 0.45
                + coverage * 0.35
                + title_overlap * 0.25
            )
            results.append(
                RetrievedChunk(
                    doc_id=item["doc_id"],
                    title=item["title"],
                    content=item["content"],
                    score=round(rerank_score, 4),
                    vector_score=round(item["vec"], 4),
                    bm25_score=round(item["bm25"], 4),
                    metadata=item["metadata"],
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]
