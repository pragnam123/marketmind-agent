"""Long-term business & user memory with token-budgeted context assembly."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from marketmind.observability import estimate_tokens
from marketmind.rag import cosine_similarity, embed_text_local


@dataclass
class MemoryItem:
    """Single long-term episodic or semantic memory entry."""

    memory_id: int
    tenant_id: str
    category: str  # "brand_voice" | "icp" | "constraint" | "campaign_outcome" | "preference"
    key: str
    content: str
    importance: float
    updated_at: float


class BusinessMemoryStore:
    """Persistent long-term memory for businesses and users."""

    def __init__(self, db_path: str, embedding_dim: int = 128) -> None:
        self.db_path = db_path
        self.embedding_dim = embedding_dim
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
                CREATE TABLE IF NOT EXISTS business_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    mem_key TEXT NOT NULL,
                    content TEXT NOT NULL,
                    importance REAL NOT NULL DEFAULT 1.0,
                    embedding_json TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(tenant_id, category, mem_key)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_mem_tenant ON business_memory(tenant_id)")

    def remember(
        self,
        tenant_id: str,
        category: str,
        key: str,
        content: str,
        importance: float = 1.0,
    ) -> dict[str, Any]:
        """Store or update a long-term business memory entry."""
        now = time.time()
        emb = embed_text_local(f"{category} {key} {content}", dim=self.embedding_dim)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO business_memory (tenant_id, category, mem_key, content, importance, embedding_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, category, mem_key) DO UPDATE SET
                    content = excluded.content,
                    importance = excluded.importance,
                    embedding_json = excluded.embedding_json,
                    updated_at = excluded.updated_at
                """,
                (tenant_id, category, key, content, float(importance), json.dumps(emb), now),
            )
        return {"tenant_id": tenant_id, "category": category, "key": key, "stored": True}

    def list_memories(self, tenant_id: str) -> list[MemoryItem]:
        """Return all stored memories for a tenant sorted by recency."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, tenant_id, category, mem_key, content, importance, updated_at
                FROM business_memory
                WHERE tenant_id = ?
                ORDER BY updated_at DESC
                """,
                (tenant_id,),
            ).fetchall()
        return [
            MemoryItem(
                memory_id=r["id"],
                tenant_id=r["tenant_id"],
                category=r["category"],
                key=r["mem_key"],
                content=r["content"],
                importance=r["importance"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def recall(
        self,
        tenant_id: str,
        query: str,
        max_tokens: int = 700,
        top_k: int = 6,
    ) -> list[MemoryItem]:
        """Retrieve relevant memories scored by semantic similarity, importance, and recency,
        packed inside a strict token budget (context engineering).
        """
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, tenant_id, category, mem_key, content, importance, embedding_json, updated_at
                FROM business_memory
                WHERE tenant_id = ?
                """,
                (tenant_id,),
            ).fetchall()

        if not rows:
            return []

        q_emb = embed_text_local(query, dim=self.embedding_dim)
        now = time.time()
        scored: list[tuple[float, MemoryItem]] = []
        for r in rows:
            emb = json.loads(r["embedding_json"])
            sim = max(0.0, cosine_similarity(q_emb, emb))
            age_days = max(0.0, (now - r["updated_at"]) / 86400.0)
            recency = math.exp(-age_days / 30.0)
            score = sim * 0.60 + min(2.0, r["importance"]) * 0.25 + recency * 0.15
            scored.append(
                (
                    score,
                    MemoryItem(
                        memory_id=r["id"],
                        tenant_id=r["tenant_id"],
                        category=r["category"],
                        key=r["mem_key"],
                        content=r["content"],
                        importance=r["importance"],
                        updated_at=r["updated_at"],
                    ),
                )
            )

        scored.sort(key=lambda x: x[0], reverse=True)

        selected: list[MemoryItem] = []
        used_tokens = 0
        for _, item in scored[:top_k]:
            line_tokens = estimate_tokens(f"[{item.category}:{item.key}] {item.content}")
            if used_tokens + line_tokens > max_tokens and selected:
                break
            selected.append(item)
            used_tokens += line_tokens
        return selected
