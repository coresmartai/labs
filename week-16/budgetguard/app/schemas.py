"""Pydantic models - every wire contract and internal data shape for CostGuard.

Two systems share this file:
  - the cost-aware ROUTER  (TaskComplexity, RouteResponse, CostReport, LLMResult)
  - the event-driven SRE BOT (Alert, Diagnosis, RemediationProposal, PendingAction)

The schemas make the FinOps story auditable: every routed call carries the tier it took,
the model it hit, whether the cache served it, and what it cost - measured, never promised.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, StrictBool


# ── The three routing tiers (the classifier's output space, frozen as an enum) ──

class TaskComplexity(str, Enum):
    """Task complexity IS the routing key - each tier maps to a different model."""

    SIMPLE = "simple"      # extraction, classification, translation -> the SLM
    MEDIUM = "medium"      # short generation, rewriting -> the mid model
    COMPLEX = "complex"    # multi-step reasoning, design, root-cause -> the frontier model


# ── LLM plumbing ────────────────────────────────────────────────────────────────

class LLMResult(BaseModel):
    """What the thin LLM wrapper returns - text plus every token count the provider reported."""

    text: str
    prompt_tokens: int                # all input tokens
    completion_tokens: int            # all output tokens, reasoning included
    cached_tokens: int = 0            # input tokens served from the provider's prompt cache
    reasoning_tokens: int = 0         # output tokens the model spent reasoning
    usage: dict[str, Any] = {}        # the provider's usage object, exactly as returned
    finish_reason: str | None = None  # "stop", or "length" when the output hit the token cap


# ── /route - the cost-aware router ──────────────────────────────────────────────

# At least one character that is not whitespace: a task or an alert of only spaces carries
# nothing to act on, and a task like that would still be sent to the model and billed.
_NOT_BLANK = r"\S"


class RouteRequest(BaseModel):
    task: str = Field(..., min_length=1, pattern=_NOT_BLANK,
                      description="The task to run - any prompt.")
    force_tier: str | None = Field(
        default=None,
        description='Skip the classifier: "simple" (small tier), "medium", or "complex" '
                    '(large tier).',
    )
    # Project 32, Task 4: who this spend belongs to. `team` must be one of `settings.teams`
    # (checked in the route, a 422 otherwise); `feature` is a short lowercase slug. Either may be
    # left out, and the spend is then reported as "untagged".
    team: str | None = Field(None, max_length=40)
    feature: str | None = Field(None, pattern=r"^[a-z0-9-]{1,40}$")


class Classification(BaseModel):
    complexity: TaskComplexity
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str                       # the plain-English trigger the classifier fired on
    routed_up: bool = False           # did the low-confidence safety valve bump the tier?


class RouteResponse(BaseModel):
    answer: str
    complexity: TaskComplexity
    tier: str                         # "small" | "medium" | "large"
    model: str                        # the exact pinned model id that served it
    # "local" - CostGuard's response cache answered: no model call, cost 0; "provider" - a real
    # call where the provider's prompt cache covered `cached_tokens`; "none" - a plain call
    cache: Literal["none", "local", "provider"]
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int                # input tokens the provider billed at the cached-input price
    reasoning_tokens: int             # the part of completion_tokens spent reasoning
    finish_reason: str | None = None  # "length" = cut at the output cap; None = unknown
    cost_usd: float                   # what this call actually cost (0 for a local cache hit)
    baseline_cost_usd: float          # what it WOULD have cost on the frontier model
    saved_usd: float                  # baseline_cost_usd - cost_usd
    classification: Classification


# ── /report - the weekly cost report (measured savings on real workload) ────────

class CostReport(BaseModel):
    window_days: int                  # the report covers the last N days (7 - "weekly")
    period_start: datetime            # UTC, inclusive
    period_end: datetime              # UTC - when the report was generated
    # The routing block - routed requests only, measured against the all-frontier baseline.
    total_requests: int
    total_cost_usd: float
    baseline_cost_usd: float          # all-frontier, no-cache counterfactual
    saved_usd: float
    saved_pct: float                  # measured, not promised
    local_cache_hits: int             # answered by CostGuard's response cache - no call, $0
    local_cache_hit_rate: float
    provider_cache_hits: int          # real calls where the provider's prompt cache covered input
    provider_cached_tokens: int       # input tokens billed at the cached-input price
    by_tier: dict[str, int]           # request count per tier
    # The SRE bot's diagnosis calls - frontier by design, so no baseline to save against.
    diagnosis_calls: int              # every attempt, an unusable reply included - each was billed
    diagnosis_cost_usd: float
    total_spend_usd: float            # everything the ledger billed: routing + diagnosis
    # Project 32, Task 4: routed spend by owner. "untagged" collects requests with no tag.
    by_team: dict[str, float] = {}
    by_feature: dict[str, float] = {}
    untagged_cost_usd: float = 0.0
    # Project 32, Task 5: requests refused by a team's daily budget, inside the window, by team.
    budget_refusals: dict[str, int] = {}


# ── SRE bot - the event-driven half ─────────────────────────────────────────────

class Alert(BaseModel):
    """The webhook payload - what a monitoring system (PagerDuty, etc.) POSTs on an incident."""

    # Length caps: an alert is a short signal, and every field goes into the diagnosis prompt, so
    # an unbounded one would be an unbounded model bill. Over the cap is a 422.
    service: str = Field(..., min_length=1, max_length=200, pattern=_NOT_BLANK)
    severity: str = Field(..., pattern="^(low|medium|high|critical)$")
    description: str = Field(..., min_length=1, max_length=4000, pattern=_NOT_BLANK)
    source: str = Field("pagerduty", max_length=100)
    # Project 32, Task 3: monitors send "resolved" when the problem clears. A resolve event marks
    # the open incident resolved; it never opens one.
    state: Literal["firing", "resolved"] = "firing"


class Diagnosis(BaseModel):
    summary: str
    likely_cause: str
    confidence: float = Field(ge=0.0, le=1.0)
    # which engine answered - the LLM, or the deterministic rule engine (the default, and the
    # live fallback) - so the approver knows what they are reading; None if it was not recorded
    diagnosed_by: Literal["llm", "rules"] | None = None


class RemediationProposal(BaseModel):
    action: str                       # what the bot proposes to do
    target: str                       # what it acts on (the service / resource)
    # How the action can be reversed once it has run - a blast-radius signal for the approver:
    #   "undo"         - an exact inverse puts the system back as it was (scale out -> scale in)
    #   "compensating" - a new forward action reverses the effect, but the original's side effects
    #                    already happened (roll back -> roll forward: the rollback still happened)
    #   "none"         - one-way: nothing reverses it (pruned logs are gone)
    reversibility: Literal["undo", "compensating", "none"]
    undo_action: str | None = None    # what POST /undo runs; None when the action is one-way
    blast_radius: str                 # "low" | "medium" | "high"


class PendingAction(BaseModel):
    """The paused remediation - created at 202, completed by the background job, decided by a human.

    `diagnosis` and `proposal` are Optional because the action EXISTS BEFORE THEY DO: the
    webhook acks with a 202 the moment the signature verifies, and the diagnosis lands a beat
    later, off the request thread. An action in "accepted" has an id and a fingerprint and
    nothing else yet - and approving it is a 409, not a remediation.
    """

    id: str
    alert: Alert
    diagnosis: Diagnosis | None = None
    proposal: RemediationProposal | None = None
    # "accepted" (queued, not yet diagnosed) -> "pending" (diagnosed, waiting on a human)
    #   -> "approved" -> "executed" (-> "undone" via POST /undo), or "pending" -> "rejected";
    #   "approved" -> "execution_failed" when the run raises or a restart cuts it off (approve
    #   again to retry, or reject);
    #   "accepted" -> "diagnosis_failed" when the diagnoser never converges within the iteration cap
    #   Project 32: "pending" -> "expired" when nobody decides within approval_ttl_s (Task 2);
    #   "approved" -> "skipped" when the check before acting finds the problem gone (Task 3)
    status: str
    fingerprint: str                  # dedupe key - a repeat of an open incident is the same one
    result: str | None = None         # execution result, once approved + executed
    decided_by: str | None = None     # the on-call email that approved or rejected it
    undone_by: str | None = None      # the on-call email that ran the undo
    # Project 32, Task 2: when the action reached the gate, and who was paged if it expired there
    pending_since: datetime | None = None
    escalated_to: str | None = None
    # Project 32, Task 3: a resolve event arrived for this incident while it was open
    resolved: bool = False


class AlertAccepted(BaseModel):
    """The 202 body. Not the diagnosis - the RECEIPT. Poll GET /actions/{id} for the rest."""

    action_id: str
    fingerprint: str
    status: str                       # "accepted" if new; a duplicate's is the existing status
    duplicate: bool = False           # true when the fingerprint dedupe caught a repeat


# Bounded like every other input: an action id is 8 hex characters, an email address at most 254.
_ACTION_ID = Field(..., min_length=1, max_length=64)
_APPROVER = Field(None, max_length=254)


class UndoRequest(BaseModel):
    action_id: str = _ACTION_ID
    # The on-call approver's email - optional in the schema, so a request that leaves it out gets
    # the bearer check (401) and then a 403, not a 422. (A body missing a required field is a 422.)
    approver: str | None = _APPROVER


class ApprovalDecision(BaseModel):
    action_id: str = _ACTION_ID
    # A JSON true or false, nothing else: lax parsing would read "yes", "on" or 1 as true, and
    # this field decides whether production changes. Anything else is a 422.
    approve: StrictBool
    # The on-call approver's email - optional in the schema, so a request that leaves it out gets
    # the bearer check (401) and then a 403, not a 422. (A body missing a required field is a 422.)
    approver: str | None = _APPROVER
