"""Typed settings - loaded once via lru_cache, never read via os.environ in business code.

The premise of this package: a prompt change is a deployment. So the active prompt
version is configuration (it ships in .env, it shows in /health), and the regression
threshold is the gate that a prompt change must clear before it can become active.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings - read from .env once at startup."""

    model_config = SettingsConfigDict(
        # Next to the package, not the current directory - so `pytest`, `uvicorn` and
        # `python regression_run.py` read the same .env from wherever they are started.
        env_file=Path(__file__).resolve().parent.parent / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- API key (required - the app always runs live) ---
    # Every /classify and /regression-check calls the model, so a real key is required and the
    # process exits loud at startup if it is missing. The CLI gate needs it too - it scores with
    # the real model. Only the tests set their own stand-in key, so `pytest` runs with none.
    openai_api_key: str = Field(min_length=1)    # an empty value is a missing key, not a key

    # --- Model pin (dated string, never "latest") ---
    openai_model: str = "gpt-5.4-mini-2026-03-17"
    request_timeout_seconds: float = Field(30.0, gt=0)   # per attempt; the SDK retries twice

    # --- Prompt versioning ---
    prompts_dir: str = "prompts"
    active_prompt_version: str = "classify@v3"   # the deployed prompt - versioned, like code

    # --- Regression gate ---
    # A prompt change must score at least this on the golden set, or CI blocks the PR.
    regression_threshold: float = Field(0.8, ge=0.0, le=1.0)
    golden_set_path: str = "data/golden_set.json"

    # --- App ---
    log_level: str = "INFO"

    @field_validator("active_prompt_version")
    @classmethod
    def _active_prompt_exists(cls, value: str, info: ValidationInfo) -> str:
        """An ACTIVE_PROMPT_VERSION with no prompt file stops the process at startup, like a
        missing key - rather than booting a server whose /health then fails on every call."""
        from app.registry import exists

        # `prompts_dir` is declared above this field, so it is already validated here.
        if not exists(value, info.data.get("prompts_dir", "prompts")):
            raise ValueError(f"unknown prompt version: {value}")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cache once - .env is read exactly once per process."""
    return Settings()
