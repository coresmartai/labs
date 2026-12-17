"""Typed settings - loaded once via lru_cache, never read via os.environ in business code.

BudgetGuard is CostGuard plus five guards (Project 32). Their settings are at the end of the
class, one block per task, so the defaults are visible in one place.

CostGuard pins THREE models - one per routing tier - as dated strings, NEVER `-latest`.
The whole FinOps thesis of the week is that most requests do not need the frontier model,
so a silent upgrade that quietly re-points a tier at a pricier model is exactly the kind of
cost regression this project exists to catch. The price list lives here too, keyed by model id,
so the ledger, the ceiling and the report all price from one source of truth.
"""
from __future__ import annotations

import re
from functools import lru_cache

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelPrice(BaseModel):
    """One model's list price, USD per 1M tokens."""

    input: float
    cached_input: float
    output: float


class Settings(BaseSettings):
    """Application settings - read from .env once at startup."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- API key (required - process exits loud on missing key) ---
    openai_api_key: str

    # Optional provider base URL - the open path (e.g. "http://localhost:11434/v1" for a
    # local Ollama). None means the real OpenAI endpoint.
    openai_base_url: str | None = None

    # Timeout for one model call, in seconds - on connecting, sending and every read, so a model
    # that sends nothing back for this long is cut off: the client closes the connection and the
    # call fails with a timeout (the provider may still finish and bill it). Not a stopwatch on
    # the whole call. No automatic retries, so one timeout ends the call.
    model_timeout_s: float = 30.0

    # --- Model pins, one per tier (dated strings, never "latest") ---
    small_model: str = "gpt-5.4-nano-2026-03-17"    # SIMPLE tier - the SLM
    medium_model: str = "gpt-5.4-mini-2026-03-17"   # MEDIUM tier
    large_model: str = "gpt-5.4-2026-03-05"         # COMPLEX tier - the frontier model

    # --- The vendor's price list (USD per 1M tokens), keyed by MODEL ID ---
    # Every call is priced by the id of the model that served it, never by its tier label.
    # INPUT, CACHED INPUT and OUTPUT are separate prices, and the gaps are the whole game:
    # output costs about 6x input (6.25x on nano, 6x on mini and the frontier) and cached input
    # is a tenth of input. A single blended "per 1K tokens" number hides that. Quoted per 1M
    # because that is the unit the price list uses - no conversion, nothing to fat-finger.
    # An id missing from the list is billed at the most expensive entry on it (app/cost.py).
    # gpt-5.4 is priced higher past 272K input tokens; these are the under-272K prices, which is
    # every call here: the cost ceiling refuses a routed request long before that size, and an
    # alert's fields are length-capped (app/schemas.py), so a diagnosis prompt stays small too.
    model_prices: dict[str, ModelPrice] = {
        "gpt-5.4-nano-2026-03-17": ModelPrice(input=0.20, cached_input=0.02, output=1.25),
        "gpt-5.4-mini-2026-03-17": ModelPrice(input=0.75, cached_input=0.075, output=4.50),
        "gpt-5.4-2026-03-05": ModelPrice(input=2.50, cached_input=0.25, output=15.00),
    }

    # --- Classifier thresholds ---
    simple_max_chars: int = 120          # short + no reasoning cue -> lean SIMPLE
    complex_min_chars: int = 800         # anything longer than this is treated as COMPLEX
    route_up_threshold: float = 0.60     # below this confidence, route UP one tier (safety valve)

    # --- Local response cache (app/cache.py) ---
    # An exact repeat is served from the local cache with no model call - $0. The provider's
    # own prompt cache is separate: it is billed from the `cached_tokens` each response reports.
    cache_enabled: bool = True

    # --- SRE bot ---
    approval_required: bool = True       # remediation waits for a human YES before executing
    # Live root-cause diagnosis is LLM-backed. Tests/replay set this False to stay key-free and
    # deterministic; the live webhook path leaves it True and falls back to the rule engine when
    # the model cannot be reached, the alert's diagnosis reaches the cost ceiling, or the
    # diagnoser itself fails (logged with its traceback). A model that
    # keeps replying with an unusable diagnosis is re-asked up to `max_iterations` times, then
    # the action is marked `diagnosis_failed`.
    use_llm_diagnosis: bool = True

    # --- SRE bot security (an unsigned webhook is a remediation button anyone can press) ---
    webhook_secret: str = Field("dev-webhook-secret", min_length=1)   # HMAC-SHA256 shared secret
    webhook_require_signature: bool = True            # keep this True anywhere real
    approve_token: str = "dev-approver-token"         # bearer token for POST /approve and /undo
    # Who may approve or undo - the stand-in for the on-call schedule service (app/oncall.py).
    oncall_roster: list[str] = ["oncall@example.com"]

    # --- Durable store for the paused action (the approval gate outlives the process) ---
    # REQUIRED - set DB_PATH in .env (or the environment). There is no default, so a missing
    # path fails at startup instead of quietly writing a database somewhere unexpected.
    db_path: str = Field(..., min_length=1)

    # --- Weekly cost report: GET /report rolls up the last N days of the ledger ---
    report_window_days: int = 7

    # --- The two caps, both enforced in app/budget.py, both surfaced on /health ---
    max_iterations: int = 8              # bounded agent loop
    cost_ceiling_usd: float = 0.05       # per-request projected-cost ceiling (one alert's
                                         # diagnosis attempts, together, are one request)

    # --- Routing-quality gate (eval_run.py) ---
    routing_quality_floor: float = 0.90  # min classifier accuracy on the frozen routing set
    # min measured saving vs all-frontier on the same set - the set measures 57.5%, so a fall
    # below 40% is a cost regression (a tier re-pinned to a pricier model), not noise
    routing_savings_floor: float = 0.40
    routing_eval_set_path: str = "data/routing_eval_set.json"

    # --- Replay regression set (the recorded alerts the SRE bot is tested against) ---
    alert_replay_set_path: str = "data/alert_replay_set.json"

    # --- App ---
    log_level: str = "INFO"
    # The largest request body accepted, in bytes - refused with a 413 before it is read, so an
    # oversized request costs no memory. 1 MiB is far more than an alert's capped fields, and
    # roomy for a task: past a few hundred KB, the cost ceiling refuses most tasks anyway.
    max_body_bytes: int = 1_048_576

    # --- Project 32, Task 1: the replay window ---
    # A delivery whose signed timestamp is more than this many seconds from now, either way, is
    # refused; an event id already seen is never processed twice (ids are kept for 2x this).
    webhook_tolerance_s: int = Field(300, ge=1)

    # --- Project 32, Task 2: approvals expire, and expiry escalates ---
    approval_ttl_s: int = Field(1800, ge=1)        # a pending action older than this expires
    escalation_contact: str = "secondary-oncall@example.com"   # who is paged when one does
    expiry_sweep_s: int = Field(60, ge=1)          # how often the server sweeps for overdue ones

    # --- Project 32, Task 4: cost attribution ---
    # The fixed list of teams a request may be tagged with. A short, checked list is what keeps
    # "support", "Support" and "support-team" from becoming three owners.
    teams: list[str] = ["support", "search", "platform"]

    # --- Project 32, Task 5: per-team daily budgets ---
    # USD per UTC day, by team. A team not listed has no budget. Example in .env:
    #   TEAM_DAILY_BUDGET_USD={"support": 5.0, "search": 2.0}
    team_daily_budget_usd: dict[str, float] = {}

    @field_validator("model_prices")
    @classmethod
    def _prices_not_empty(cls, v: dict[str, ModelPrice]) -> dict[str, ModelPrice]:
        if not v:
            raise ValueError("model_prices must list at least one model")
        return v

    @field_validator("approve_token")
    @classmethod
    def _token_is_a_bearer_token(cls, v: str) -> str:
        # RFC 6750 b64token: the only characters a client can send in `Authorization: Bearer`.
        if not re.fullmatch(r"[A-Za-z0-9\-._~+/]+=*", v):
            raise ValueError("approve_token must use only A-Z a-z 0-9 - . _ ~ + / (and trailing =)")
        return v


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cache once - .env is read exactly once per process."""
    return Settings()
