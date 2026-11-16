"""Typed settings - loaded once via lru_cache, never read via os.environ in business code.

ReliabilityKit names TWO models: the production model the app runs on today,
and a candidate model the upgrade checker A/B-tests against a frozen test set.

Production is a DATED pin and never `-latest` - a silent model upgrade is exactly the
failure this week exists to prevent. The candidate has no date in its id: its vendor ships
it under one plain id. Whether that id is fixed is a question for the vendor's docs, not the
string - see `candidate_model` below. Anything you promote onto, you pin.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings - read from .env once at startup."""

    model_config = SettingsConfigDict(
        # Next to the package, not the current directory - so `uvicorn`, `pytest` and
        # `python eval_run.py` read the same .env from wherever they are started.
        env_file=Path(__file__).resolve().parent.parent / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- API key (required - the app always runs live) ---
    # /generate and /upgrade-check call the model, so a real key is required and the
    # process exits loud at startup if it is missing. The CLI upgrade gate needs it too - it scores
    # both models live. Only the tests set their own stand-in key, so `pytest` runs with none.
    openai_api_key: str = Field(min_length=1)    # an empty value is a missing key, not a key

    # --- Models: production is a dated pin, the candidate an undated id (see the note) ---
    openai_model: str = "gpt-5.4-mini-2026-03-17"        # production pin - dated, immutable
    request_timeout_seconds: float = Field(60.0, gt=0)   # per attempt; the SDK retries twice
    # The upgrade candidate. NOTE the asymmetry: `gpt-5.6-luna` has no date in its id - the
    # vendor ships it under this one plain id, so there is no dated variant to pick. A missing
    # date no longer means a model can move: some vendors promise a plain id never changes and
    # ship updates under new ids. But the string cannot tell you which kind this is - only the
    # vendor's documentation can, so read it before you trust a score. Promote exactly the id
    # you scored; if it is not documented as fixed, treat the A/B as provisional and re-run
    # the gate before every rollout. `served_models` on the report shows what the provider
    # says it ran.
    # Leave it empty and the app still starts - only /upgrade-check (400) and eval_run.py
    # (exit 3) refuse until a candidate is set.
    candidate_model: str = "gpt-5.6-luna"                # upgrade candidate under A/B test

    # --- Prompt versioning ---
    # The active prompt version. A prompt change is a deployment: bump this, run the
    # regression gate, tag the release. The /health chip surfaces it so the running
    # version is never a mystery in production.
    prompt_version: str = "extract@v3"

    # --- Parsing-fallback ladder ---
    fallback_max_attempts: int = Field(2, ge=0)        # correction-prompt retries; 0 = none
    # Consecutive failures that trip the breaker. 0 would mean "open before the first request"
    # - a server that refuses everything - so it is refused at startup instead.
    circuit_breaker_threshold: int = Field(3, ge=1)
    # How long an open breaker refuses before requests are tried again (half-open). Without a
    # cooldown it could never close: a refused request never gets the chance to succeed.
    circuit_cooldown_seconds: float = Field(30.0, gt=0)

    # --- Model-upgrade gate ---
    # Candidate must score within this margin of the baseline on the frozen set to pass.
    upgrade_regression_tolerance: float = Field(0.02, ge=0.0, le=1.0)
    frozen_test_set_path: str = "data/frozen_test_set.json"
    # TASK 2: a regression on any case at or above this weight vetoes promotion, whatever
    # the aggregate delta says. Four fixed and four broken scores the same as nothing changed.
    veto_weight: int = Field(3, ge=1)
    # TASK 4: canary routing. canary_share is the STARTING percentage of traffic sent to the
    # candidate; it is changed at runtime with POST /canary, never by a redeploy.
    canary_share: int = Field(0, ge=0, le=100)
    canary_min_requests: int = Field(20, ge=1)
    canary_halt_margin: float = Field(0.02, ge=0.0, le=1.0)
    # TASK 5: where each upgrade decision is appended.
    decision_log_path: str = "data/decision_log.md"

    # The metric and threshold that halt a canary - decided BEFORE the rollout, stamped onto
    # every UpgradeReport, and copied into UPGRADE_DECISION_LOG.md. Written down in advance
    # it is a guardrail; argued mid-incident it is a negotiation you will lose.
    rollback_trigger: str = "error_rate > 2% over a 5-minute window halts the canary"

    # --- App ---
    log_level: str = "INFO"

    @field_validator("prompt_version")
    @classmethod
    def _prompt_version_exists(cls, value: str) -> str:
        """A PROMPT_VERSION with no template stops the process at startup, like a missing key -
        it is never quietly swapped for another version on the first request."""
        from app.prompts import UnknownPromptVersion, resolve_tag

        try:
            return resolve_tag(value)
        except UnknownPromptVersion as exc:
            raise ValueError(str(exc)) from exc    # pydantic reports ValueErrors as settings errors


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cache once - .env is read exactly once per process."""
    return Settings()
