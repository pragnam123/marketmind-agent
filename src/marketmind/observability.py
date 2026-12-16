"""Structured tracing, token/cost accounting, and response caching."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


# Approximate pricing per 1M tokens (USD) for cost guardrails & observability.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "local-fast": (0.0, 0.0),
    "local-reasoning": (0.0, 0.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


def estimate_tokens(text: str) -> int:
    """Lightweight deterministic token estimator (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a single LLM call."""
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.50, 1.50))
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000, 6)


@dataclass
class TraceSpan:
    """Single execution span inside an agent run."""

    name: str
    kind: str  # "routing" | "rag" | "memory" | "llm" | "tool" | "cache"
    duration_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentTrace:
    """End-to-end observability record for one agent request."""

    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    tenant_id: str = "default"
    query: str = ""
    model_tier: str = "fast"
    model_name: str = "local-fast"
    cache_hit: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    total_duration_ms: float = 0.0
    spans: list[TraceSpan] = field(default_factory=list)

    def add_span(self, name: str, kind: str, start_ts: float, **metadata: Any) -> None:
        duration_ms = round((time.perf_counter() - start_ts) * 1000, 2)
        self.spans.append(TraceSpan(name=name, kind=kind, duration_ms=duration_ms, metadata=metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "spans": [asdict(s) for s in self.spans],
        }


class TraceStore:
    """In-memory ring buffer storing recent agent traces and TTL response cache."""

    def __init__(self, max_traces: int = 200, cache_ttl_seconds: float = 300.0) -> None:
        self._traces: list[dict[str, Any]] = []
        self._max_traces = max_traces
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._cache_ttl = cache_ttl_seconds

    @staticmethod
    def cache_key(tenant_id: str, query: str, mode: str) -> str:
        raw = json.dumps({"t": tenant_id, "q": query.strip().lower(), "m": mode}, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get_cached(self, key: str) -> dict[str, Any] | None:
        entry = self._cache.get(key)
        if not entry:
            return None
        expires_at, payload = entry
        if time.time() > expires_at:
            self._cache.pop(key, None)
            return None
        return payload

    def set_cached(self, key: str, payload: dict[str, Any]) -> None:
        self._cache[key] = (time.time() + self._cache_ttl, payload)

    def invalidate_tenant(self, tenant_id: str) -> None:
        self._cache.clear()

    def record(self, trace: AgentTrace) -> None:
        self._traces.append(trace.to_dict())
        if len(self._traces) > self._max_traces:
            self._traces = self._traces[-self._max_traces :]

    def list_traces(self, limit: int = 20) -> list[dict[str, Any]]:
        return list(reversed(self._traces[-limit:]))
