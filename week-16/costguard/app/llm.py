"""Thin SDK wrapper - the router and the SRE bot never call the SDK directly.

This is the provider seam: swap the body of `complete()` / `diagnose()` to swap providers, and
the callers do not care. The OpenAI import is deferred into `_create`, the one function that
calls the SDK, so importing the app does not load it.

Two entry points:
  - `complete()` - the router's single-turn call; returns token usage alongside the text because
    the whole week is about measuring cost, and cost is tokens × rate.
  - `diagnose()` - the SRE bot's LLM root-cause diagnosis; returns a structured `Diagnosis`.
"""
from __future__ import annotations

import json
import logging

from app.budget import DEFAULT_MAX_COMPLETION_TOKENS, DIAGNOSIS_MAX_COMPLETION_TOKENS, guard_cost
from app.config import get_settings
from app.cost import CostRecord, cost_of, current_spend, get_ledger
from app.schemas import Alert, Diagnosis, LLMResult
from app.sre import UnusableDiagnosis

logger = logging.getLogger(__name__)

# The stable instruction prefix for root-cause diagnosis - JSON out, so we can parse it.
_DIAGNOSE_SYSTEM = (
    "You are an SRE incident diagnoser. Given one alert, identify the single most likely root "
    "cause. Be concrete and concise. Respond ONLY as a JSON object with exactly these keys: "
    '"summary" (one short line), "likely_cause" (one sentence), "confidence" (a float 0-1).'
)


# The router call's own system message - app/router.py prices it into the cost ceiling.
COMPLETE_SYSTEM = "You are a concise, accurate assistant."


class ModelError(Exception):
    """The provider refused or failed the call (bad key, rate limit, network, 5xx).

    `/route` answers it with a 502; a diagnosis falls back to the rule engine."""


class ModelTimeout(ModelError):
    """A model call ran past `model_timeout_s`; the connection was closed and nothing came back."""

    def __init__(self, timeout_s: float) -> None:
        super().__init__(f"model call exceeded {timeout_s:g}s")
        self.timeout_s = timeout_s


def _create(settings, **request):
    """One chat completion with a timeout and no automatic retries.

    `model_timeout_s` bounds connecting, sending and every read: a model that sends nothing back
    for that long is cut off - the client closes the connection and this raises `ModelTimeout`. It
    is not a stopwatch on the whole call: a server that keeps sending a trickle of bytes keeps it
    alive.
    Closing the connection stops CostGuard waiting, not necessarily the provider generating: a
    cut-off non-streaming request may still run to completion and be billed in full, and that
    spend never reaches the ledger, because no usage comes back. Any other provider failure
    raises `ModelError`, so callers can tell "the model failed" apart from a bug in their own
    code.
    """
    import openai  # deferred - importing the app does not load the SDK

    try:
        # `with` closes the client's connection pool when the call returns or raises, not
        # whenever garbage collection gets to it.
        with openai.OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url,
                           timeout=settings.model_timeout_s, max_retries=0) as client:
            return client.chat.completions.create(**request)
    except openai.APITimeoutError as exc:
        raise ModelTimeout(settings.model_timeout_s) from exc
    except openai.OpenAIError as exc:
        raise ModelError(str(exc)) from exc


def _result(completion) -> LLMResult:
    """The reply text plus every token count the provider reported for it."""
    usage = completion.usage
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    completion_details = getattr(usage, "completion_tokens_details", None)
    return LLMResult(
        text=completion.choices[0].message.content or "",
        prompt_tokens=usage.prompt_tokens if usage else 0,
        completion_tokens=usage.completion_tokens if usage else 0,
        cached_tokens=(getattr(prompt_details, "cached_tokens", None) or 0),
        reasoning_tokens=(getattr(completion_details, "reasoning_tokens", None) or 0),
        usage=usage.model_dump() if usage else {},
        # an OpenAI-compatible server may omit it - unknown, not "stop"
        finish_reason=getattr(completion.choices[0], "finish_reason", None),
    )


def record_diagnosis(result: LLMResult, model: str) -> None:
    """Bill one diagnosis attempt to the ledger - a reply the job cannot use was still paid for."""
    get_ledger().record(CostRecord(
        tier="large", model=model, kind="diagnosis",
        prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
        cost_usd=cost_of(result.prompt_tokens, result.completion_tokens, model,
                         result.cached_tokens),
        cache="provider" if result.cached_tokens else "none", cached_tokens=result.cached_tokens,
        reasoning_tokens=result.reasoning_tokens, usage=result.usage))


def complete(prompt: str, model: str) -> LLMResult:
    """Return the model's text plus token usage for a single-turn prompt.

    `model` is passed explicitly by the router so the SAME wrapper serves every tier -
    the SLM, the mid model, and the frontier model all flow through this one function.
    """
    settings = get_settings()

    # base_url is the open path: point it at a local Ollama and the same wrapper serves it.
    completion = _create(
        settings,
        model=model,
        max_completion_tokens=DEFAULT_MAX_COMPLETION_TOKENS,   # the cap the cost ceiling prices
        temperature=0,
        messages=[
            {"role": "system", "content": COMPLETE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
    )
    result = _result(completion)
    logger.info("llm.complete model=%s ptok=%d cached=%d ctok=%d reasoning=%d", model,
                result.prompt_tokens, result.cached_tokens, result.completion_tokens,
                result.reasoning_tokens)
    return result


def diagnose(alert: Alert) -> Diagnosis:
    """LLM root-cause diagnosis for an alert - the live SRE path.

    Root-cause analysis is reasoning work, so it goes to the frontier model. Output is asked for
    as JSON and parsed into a `Diagnosis`. A reply that is not a usable diagnosis raises
    `UnusableDiagnosis`, and the job asks again inside its iteration budget; if the model cannot
    be reached at all, the caller (`main._diagnose`) falls back to the deterministic rule engine.

    Every attempt passes the cost ceiling first, counting what this alert's earlier attempts
    already cost (the job meters them): a diagnosis spends at most `cost_ceiling_usd` per alert,
    however many attempts it takes. Over it, `BudgetExceeded` - and the caller falls back too.
    """
    settings = get_settings()
    user = (f"service: {alert.service}\nseverity: {alert.severity}\n"
            f"description: {alert.description}\nsource: {alert.source}")
    guard_cost([_DIAGNOSE_SYSTEM, user], settings.large_model,
               max_completion_tokens=DIAGNOSIS_MAX_COMPLETION_TOKENS, already_spent=current_spend())

    completion = _create(
        settings,
        model=settings.large_model,          # root cause is reasoning -> the frontier tier
        max_completion_tokens=DIAGNOSIS_MAX_COMPLETION_TOKENS,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": _DIAGNOSE_SYSTEM},
            {"role": "user", "content": user},
        ],
    )
    reply = _result(completion)
    record_diagnosis(reply, settings.large_model)   # billed before it is parsed: every attempt pays
    try:
        data = json.loads(reply.text)
        likely_cause = data["likely_cause"]
        confidence = min(1.0, max(0.0, float(data.get("confidence", 0.7))))
    except (ValueError, KeyError, TypeError) as exc:
        raise UnusableDiagnosis(f"model reply is not a usable diagnosis: {exc}") from exc
    # JSON lets the model send null, a number or a list here - only real text is a root cause
    if not isinstance(likely_cause, str) or not likely_cause.strip():
        raise UnusableDiagnosis("model reply has no likely_cause text")
    summary = data.get("summary")
    diagnosis = Diagnosis(
        summary=summary.strip() if isinstance(summary, str) and summary.strip()
        else f"{alert.severity.upper()} on {alert.service}",
        likely_cause=likely_cause.strip(),
        confidence=confidence,
        diagnosed_by="llm",
    )
    logger.info("llm.diagnose model=%s service=%s cause=%s",
                settings.large_model, alert.service, diagnosis.likely_cause[:60])
    return diagnosis
