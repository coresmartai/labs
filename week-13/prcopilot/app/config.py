"""Typed settings - loaded once via lru_cache, never read via os.environ in business code."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings - read from .env once at startup."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    # --- API key (required - every run streams live from the SDK) ---
    openai_api_key: str

    # --- Model pin (never use "latest" - silent upgrades break evals) ---
    openai_model: str = "gpt-5.4-mini-2026-03-17"

    # --- Provider seam. Leave unset for OpenAI; point it at any OpenAI-compatible
    # server (Ollama, vLLM) to run a self-hosted model with no code change. ---
    openai_base_url: str | None = None

    # --- Feedback loop storage (stdlib sqlite3 + a JSONL bridge to BreakRAG) ---
    feedback_db_path: str = "feedback.db"
    eval_signals_path: str = "eval_signals.jsonl"

    # --- TASK 3: how long a parked action stays approvable, in seconds ---
    pending_ttl_seconds: int = 900

    # --- App ---
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cache once - .env is read exactly once per process."""
    return Settings()
