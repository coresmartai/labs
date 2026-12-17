"""Cost-aware router - classify the task, route to the cheapest capable model, cache, measure.

The flow, top to bottom:
    classify -> (route-up safety valve) -> pick tier+model -> cost ceiling -> cache lookup
             -> LLM call on miss -> record cost -> return a fully-measured RouteResponse

The cost ceiling sits after tier selection because it prices the call by the model that will
serve it, and before the cache and the LLM call so a rejected request buys nothing.

`generate(prompt, model)` is injected so tests and the eval gate drive the router with a stub
and no network; `main.py` passes a thin adapter over `app/llm.py`. Every response carries what
it cost AND what it would have cost on the frontier model - the saving is measured per call.
"""
from __future__ import annotations

import logging
from typing import Callable

from app.budget import TeamBudgetExceeded, guard_cost, project_cost
from app.cache import get_cache
from app.classifier import classify
from app.config import get_settings
from app.cost import CostRecord, cost_of, get_ledger
from app.llm import COMPLETE_SYSTEM
from app.schemas import Classification, LLMResult, RouteResponse, TaskComplexity

logger = logging.getLogger(__name__)

# Stable prefix first, variable task last - the shape provider prefix caching needs. This local
# cache is exact-match on the whole prompt (see cache.py), so it hits only on an identical task.
_SYSTEM_PREFIX = (
    "You are CostGuard, a routing assistant. Answer the user's task directly and concisely. "
    "Do not add commentary about which model you are.\n\nTASK:\n"
)

# Complexity -> (tier name, settings attribute holding the pinned model id).
_TIER_BY_COMPLEXITY: dict[TaskComplexity, tuple[str, str]] = {
    TaskComplexity.SIMPLE: ("small", "small_model"),
    TaskComplexity.MEDIUM: ("medium", "medium_model"),
    TaskComplexity.COMPLEX: ("large", "large_model"),
}

# The ladder used by the route-up safety valve.
_ROUTE_UP = {
    TaskComplexity.SIMPLE: TaskComplexity.MEDIUM,
    TaskComplexity.MEDIUM: TaskComplexity.COMPLEX,
    TaskComplexity.COMPLEX: TaskComplexity.COMPLEX,   # already at the top
}


def parse_force_tier(force_tier: str | None) -> TaskComplexity | None:
    """The forced complexity, or None - a ValueError naming the valid values if it is not one."""
    if force_tier is None:
        return None
    try:
        return TaskComplexity(force_tier)
    except ValueError:
        valid = ", ".join(c.value for c in TaskComplexity)
        raise ValueError(f"{force_tier!r} - use one of: {valid}") from None


def _resolve_complexity(task: str, force_tier: str | None) -> Classification:
    """Classify, then apply the low-confidence route-up safety valve (unless forced)."""
    forced = parse_force_tier(force_tier)
    if forced is not None:
        return Classification(complexity=forced, confidence=1.0, reason="forced tier")

    c = classify(task)
    settings = get_settings()
    if c.confidence < settings.route_up_threshold and c.complexity != TaskComplexity.COMPLEX:
        bumped = _ROUTE_UP[c.complexity]
        logger.info("route-up: confidence %.2f < %.2f - %s -> %s",
                    c.confidence, settings.route_up_threshold, c.complexity, bumped)
        return Classification(complexity=bumped, confidence=c.confidence,
                              reason=f"routed up from {c.complexity.value} (low confidence)",
                              routed_up=True)
    return c


def route(task: str, generate: Callable[[str, str], LLMResult],
          force_tier: str | None = None, team: str | None = None,
          feature: str | None = None) -> RouteResponse:
    """Route one task and return a fully-measured response.

    `generate(prompt, model)` returns an `LLMResult`; it is injected so the router is
    testable with no network. On an exact-match local cache hit the stored answer is reused with
    no model call, so it costs $0; a real call is billed from the tokens it reports, including
    the input the provider's own prompt cache covered.

    Project 32: `team` and `feature` go on the cost record (Task 4), and a team over its daily
    budget is refused before the model is called (Task 5). A local cache hit is free, so it is
    never refused.
    """
    settings = get_settings()
    classification = _resolve_complexity(task, force_tier)
    tier, model_attr = _TIER_BY_COMPLEXITY[classification.complexity]
    model = getattr(settings, model_attr)

    prompt = _SYSTEM_PREFIX + task

    # THE COST CEILING, enforced BEFORE the cache lookup and BEFORE generate() - an oversized
    # request is rejected before a single token is bought, and nothing lands in the ledger.
    # It prices everything the call sends: the wrapper's system message and this prompt.
    guard_cost([COMPLETE_SYSTEM, prompt], model)

    cache = get_cache()

    cached = cache.get(model, prompt) if settings.cache_enabled else None
    if cached is not None:
        # A local hit makes no model call, so it buys nothing: $0.
        return _record(cached, classification, tier, model, cache="local",
                       cached_tokens=0, cost=0.0, team=team, feature=feature)

    # TODO(TASK 5): refuse a team over its daily budget here, before the model call.
    result = generate(prompt, model)
    if settings.cache_enabled:
        cache.put(model, prompt, result)
    # Input the provider served from ITS prompt cache bills at the cached-input price.
    cost = cost_of(result.prompt_tokens, result.completion_tokens, model, result.cached_tokens)
    return _record(result, classification, tier, model,
                   cache="provider" if result.cached_tokens else "none",
                   cached_tokens=result.cached_tokens, cost=cost, team=team, feature=feature)




def _record(result: LLMResult, classification: Classification, tier: str, model: str, *,
            cache: str, cached_tokens: int, cost: float, team: str | None = None,
            feature: str | None = None) -> RouteResponse:
    """Write the call to the ledger - every token count the provider reported - and build the
    fully-measured response."""
    get_ledger().record(CostRecord(tier=tier, model=model,
                                   prompt_tokens=result.prompt_tokens,
                                   completion_tokens=result.completion_tokens,
                                   cost_usd=cost, cache=cache,
                                   cached_tokens=cached_tokens,
                                   reasoning_tokens=result.reasoning_tokens,
                                   # a local hit called no provider, so it has no usage of its own
                                   usage={} if cache == "local" else result.usage,
                                   # TODO(TASK 4): team and feature, "untagged" when absent
                                   ))
    settings = get_settings()
    # All-frontier, no-cache counterfactual for THIS call - same tokens, frontier prices.
    baseline = cost_of(result.prompt_tokens, result.completion_tokens, settings.large_model)
    return RouteResponse(
        answer=result.text,
        complexity=classification.complexity,
        tier=tier,
        model=model,
        cache=cache,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        cached_tokens=cached_tokens,
        reasoning_tokens=result.reasoning_tokens,
        finish_reason=result.finish_reason,
        cost_usd=cost,
        baseline_cost_usd=baseline,
        saved_usd=round(baseline - cost, 6),
        classification=classification,
    )
