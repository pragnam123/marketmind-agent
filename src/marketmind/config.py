"""Runtime configuration and budget guardrails for MarketMind AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    llm_provider: str = os.getenv("LLM_PROVIDER", "local").lower()
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    fast_model: str = os.getenv("FAST_MODEL", "gpt-4o-mini")
    reasoning_model: str = os.getenv("REASONING_MODEL", "gpt-4o")
    database_path: str = os.getenv(
        "DATABASE_PATH",
        str(Path(__file__).resolve().parents[2] / "data" / "marketmind.db"),
    )
    max_step_budget: int = int(os.getenv("MAX_STEP_BUDGET", "6"))
    max_context_tokens: int = int(os.getenv("MAX_CONTEXT_TOKENS", "3000"))
    max_cost_usd_per_run: float = float(os.getenv("MAX_COST_USD_PER_RUN", "0.25"))
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "128"))


def get_settings() -> Settings:
    """Return a fresh Settings instance from the current environment."""
    return Settings()
