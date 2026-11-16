"""Typed settings - loaded once via lru_cache, never read via os.environ in business code."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """DeployCore settings - read from .env once at startup.

    The answer path always calls the pinned model through the OpenAI SDK, so
    ``OPENAI_API_KEY`` is required - the app, the tests and the eval gate all need a
    real key and spend real (small) money. There is no scripted fallback: the gate
    scores the exact answer path you ship.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- API key (required - the answer path always calls the live model) ---
    openai_api_key: str

    # --- Model pin (always a dated id; a moving "-latest" alias breaks evals) ---
    openai_model: str = "gpt-5.4-mini-2026-03-17"

    # --- Prompt version - prompts are code; this stamps onto /version and /ask ---
    prompt_version: str = "answer-v4"

    request_timeout_seconds: int = 60

    # --- Eval gate: the CI deploy gate fails below this golden-set pass rate ---
    eval_threshold: float = 0.80
    golden_set_path: str = "data/golden_set.jsonl"

    # --- App ---
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cache once - .env is read exactly once per process."""
    return Settings()
