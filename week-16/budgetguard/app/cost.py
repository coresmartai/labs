"""Cost ledger + weekly report - the FinOps backbone.

Every model call is recorded here with the tokens it used, the tier it took, whether the cache
served it, and when - the router's calls AND the SRE bot's diagnosis calls, because both are
spend. The weekly report is computed from the last `report_window_days` (7) of those records:
the routed spend, the all-frontier / no-cache counterfactual, and the DELTA between them. That
delta is the number you put in front of a VP - and it is a *measured* number from real
workload, never a promised percentage off a slide. Diagnosis spend is reported on its own line:
it runs on the frontier model by design, so it has no cheaper counterfactual to save against.

Every record also lands in the meter of the request that made it (`metered_request()`), which
is how the cost measurement middleware in `main.py` prices a request without the endpoint
knowing it is being measured.

The ledger is process-level (a real system writes these as OpenTelemetry span attributes and
aggregates in the collector); here it is an in-memory list so the endpoint and the tests can
read it directly.
"""
from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

from app.config import ModelPrice, get_settings
from app.schemas import CostReport

logger = logging.getLogger(__name__)


def price_for_model(model: str) -> ModelPrice:
    """The list price of the model id that served a call - the single source of truth is config.py.

    Priced by MODEL ID, never by tier label: re-point a tier at another model and its calls
    are billed at that model's price. An id missing from the price list is billed at the most
    expensive entry ON the list, and logged, so a silent re-pin to an unpriced model shows up as
    vanished savings instead of a smiling report. That is a floor, not a guarantee: a model
    pricier than everything listed is still under-billed until you add its price.
    """
    prices = get_settings().model_prices
    price = prices.get(model)
    if price is None:
        fallback = _highest_listed()
        logger.warning("model %s is not on the price list - billed at the highest listed "
                       "price (%s)", model, fallback)
        price = prices[fallback]
    return price


def _highest_listed() -> str:
    """The most expensive model id on the price list - what an unlisted model is billed as."""
    prices = get_settings().model_prices
    return max(prices, key=lambda m: (prices[m].output, prices[m].input))


def unpriced_models() -> list[str]:
    """The tier pins missing from the price list - checked once at startup, before any call."""
    s = get_settings()
    pins = dict.fromkeys((s.small_model, s.medium_model, s.large_model))
    missing = [m for m in pins if m not in s.model_prices]
    for model in missing:
        logger.warning("no price listed for model %s - its calls will be billed at the highest "
                       "listed price (%s); a model pricier than that is under-billed until you "
                       "add it", model, _highest_listed())
    return missing


def cost_of(prompt_tokens: int, completion_tokens: int, model: str,
            cached_tokens: int = 0) -> float:
    """What one call cost: fresh input x input price + cached input x cached-input price
    + output x output price.

    `cached_tokens` is the part of `prompt_tokens` the provider served from its prompt cache
    (reported by the API); reasoning tokens are already inside `completion_tokens` and bill as
    output.
    """
    p = price_for_model(model)
    fresh = prompt_tokens - cached_tokens
    usd = (fresh * p.input + cached_tokens * p.cached_input
           + completion_tokens * p.output) / 1_000_000
    return round(usd, 6)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class CostRecord:
    tier: str
    model: str
    prompt_tokens: int       # all input tokens; the fresh ones bill at the INPUT price
    completion_tokens: int   # billed at the OUTPUT price - always, hit or miss (includes reasoning)
    cost_usd: float          # what the call cost, priced by model id (see cost_of)
    # "local"    - served by CostGuard's response cache: no model call, $0 (the token counts
    #              are the stored call's - what the hit did not re-buy)
    # "provider" - a real call where the provider's prompt cache covered `cached_tokens`
    # "none"     - a real call, no cache involved
    cache: str
    kind: str = "route"      # "route" (the router) | "diagnosis" (the SRE bot's root-cause call)
    cached_tokens: int = 0   # input tokens the PROVIDER billed at the cached-input price
    reasoning_tokens: int = 0            # the part of completion_tokens the model spent reasoning
    usage: dict[str, Any] = field(default_factory=dict)   # the provider's usage object, as returned
    at: datetime = field(default_factory=_utcnow)   # when the call was made (UTC)
    # Project 32, Task 4: who the spend belongs to - set at request time, "untagged" if nobody said
    team: str = "untagged"
    feature: str = "untagged"

    @property
    def tokens(self) -> int:
        """Total tokens - reporting convenience only; nothing is ever BILLED on this."""
        return self.prompt_tokens + self.completion_tokens


# The meter of the request currently running - set by `metered_request()`, None outside one.
# A ContextVar, not a global: concurrent requests each see only their own meter, including
# on the threadpool a sync endpoint runs on.
_request_spend: ContextVar[list[float] | None] = ContextVar("request_spend", default=None)


def current_spend() -> float:
    """What the running meter has recorded so far - 0.0 outside one."""
    spend = _request_spend.get()
    return round(sum(spend), 6) if spend else 0.0


@contextmanager
def metered_request() -> Iterator[list[float]]:
    """Collect the cost of every call recorded while this block runs - one request's meter."""
    spend: list[float] = []
    token = _request_spend.set(spend)
    try:
        yield spend
    finally:
        _request_spend.reset(token)


class CostLedger:
    """Append-only record of every model call, plus the report that rolls them up."""

    def __init__(self) -> None:
        self._lock = threading.Lock()   # /route is a sync handler - it runs on a threadpool
        self._records: list[CostRecord] = []
        self._refusals: list[tuple[str, datetime]] = []   # Task 5: (team, when) per refusal

    def record(self, rec: CostRecord) -> None:
        with self._lock:
            self._records.append(rec)
        spend = _request_spend.get()
        if spend is not None:
            spend.append(rec.cost_usd)

    # TODO(TASK 5): team_spend_today(team) - the team's spend since 00:00 UTC today - and
    # record_refusal(team), so refusals can be counted in the report.

    def report(self, now: datetime | None = None) -> CostReport:
        """Roll the last `report_window_days` of the ledger into the weekly report."""
        window_days = get_settings().report_window_days
        period_end = now or _utcnow()
        period_start = period_end - timedelta(days=window_days)
        with self._lock:
            window = [r for r in self._records if period_start <= r.at <= period_end]
            refusals = [t for t, at in self._refusals if period_start <= at <= period_end]
        records = [r for r in window if r.kind == "route"]
        diagnoses = [r for r in window if r.kind == "diagnosis"]

        total_cost = round(sum(r.cost_usd for r in records), 6)
        # Baseline: what every request WOULD have cost on the frontier model with NO cache -
        # same tokens, frontier input AND output rates, no cache discount.
        frontier = get_settings().large_model
        baseline = round(
            sum(cost_of(r.prompt_tokens, r.completion_tokens, frontier) for r in records), 6
        )
        saved = round(baseline - total_cost, 6)
        saved_pct = round(saved / baseline * 100, 1) if baseline else 0.0

        local_hits = sum(1 for r in records if r.cache == "local")
        local_hit_rate = round(local_hits / len(records), 3) if records else 0.0
        provider_hits = [r for r in records if r.cache == "provider"]

        by_tier: dict[str, int] = {}
        for r in records:
            by_tier[r.tier] = by_tier.get(r.tier, 0) + 1

        diagnosis_cost = round(sum(r.cost_usd for r in diagnoses), 6)

        # TODO(TASK 4): routed spend by team and by feature, and the untagged total.
        by_team: dict[str, float] = {}
        by_feature: dict[str, float] = {}
        untagged = 0.0
        budget_refusals: dict[str, int] = {}   # TODO(TASK 5): count refusals by team

        logger.info("cost report: %d reqs, $%.6f actual vs $%.6f baseline (saved %.1f%%); "
                    "%d diagnosis calls $%.6f", len(records), total_cost, baseline, saved_pct,
                    len(diagnoses), diagnosis_cost)
        return CostReport(
            window_days=window_days,
            period_start=period_start,
            period_end=period_end,
            total_requests=len(records),
            total_cost_usd=total_cost,
            baseline_cost_usd=baseline,
            saved_usd=saved,
            saved_pct=saved_pct,
            local_cache_hits=local_hits,
            local_cache_hit_rate=local_hit_rate,
            provider_cache_hits=len(provider_hits),
            provider_cached_tokens=sum(r.cached_tokens for r in provider_hits),
            by_tier=by_tier,
            diagnosis_calls=len(diagnoses),
            diagnosis_cost_usd=diagnosis_cost,
            total_spend_usd=round(total_cost + diagnosis_cost, 6),
            by_team=by_team,
            by_feature=by_feature,
            untagged_cost_usd=untagged,
            budget_refusals=budget_refusals,
        )

    def reset(self) -> None:
        """Test/ops helper - clear the ledger."""
        with self._lock:
            self._records.clear()
            self._refusals.clear()


# Process-level ledger - shared across requests.
_ledger = CostLedger()


def get_ledger() -> CostLedger:
    return _ledger
