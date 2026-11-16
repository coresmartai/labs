"""Pydantic models for WorkbenchAI's request, frame-payload and tool contracts.

This build is the integrative build: the streaming shell plus the trust layer
built earlier this week, plus the feedback loop this build adds. The SSE stream
carries four content frame types over one connection; three of them have a
typed payload here (`ToolTrace`, `Citation`, `PendingAction`) and `token` does
not - a delta is one string. The envelopes stay plain dicts in `main.py`, next
to the generator that emits them; what is typed here is what the React UI has
to render without guessing.

The tool input/output models at the bottom double as the OpenAI function-
calling schema source: `app/tools.py` generates each tool's JSON Schema from
its input model via `model_json_schema()`, so the schema the model sees can
never drift from what `execute_tool()` actually parses.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


# ── Request shapes ────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str


class ApprovalRequest(BaseModel):
    action_id: str
    decision: Literal["approve", "deny"]


class Feedback(BaseModel):
    message_id: str
    question: str
    answer: str
    rating: Literal["up", "down"]
    correction: str | None = None


# ── Stream frame payloads (the contract the UI switches on) ───────────────────

class Citation(BaseModel):
    marker: str            # e.g. "[1]"
    source: str            # source path as tools.py emits it (e.g. runbooks/billing-api.md)
    quote: str             # the supporting span
    url: str | None = None


class ToolTrace(BaseModel):
    name: str
    args: dict[str, Any]
    result: dict[str, Any] | None = None
    latency_ms: int = 0
    # Reserved, and always None in this build: the trace is emitted before any
    # approval exists, and /approve returns its own result rather than re-emitting
    # the trace. Kept so the frame shape is stable if a later build fills it in.
    approved: bool | None = None


class PendingAction(BaseModel):
    action_id: str
    tool: str
    args: dict[str, Any]
    reason: str            # why the agent wants to run this


# ── Response shapes ───────────────────────────────────────────────────────────

class ApprovalResult(BaseModel):
    action_id: str
    decision: Literal["approve", "deny"]
    executed: bool
    result: dict[str, Any] | None = None


class FeedbackResult(BaseModel):
    feedback_id: int
    stored: bool
    eval_signal_queued: bool   # True when this fed an offline eval case


class EvalSignal(BaseModel):
    """The BreakRAG-shaped record written on a thumbs-down or correction."""
    message_id: str
    question: str
    answer: str
    correction: str | None = None
    citations: list[str] = Field(default_factory=list)
    origin: str = "workbenchai_online"


# ── Tool input/output shapes (validated by execute_tool in app/tools.py) ──────
# The model never sees a raw dict; it sees JSON Schema generated from the
# input models below. `RestartServiceInput.service` is Literal-constrained -
# it is the one gated, side-effecting call, and its targets are exactly the
# restartable services in runbooks/ (logrotate.md is a procedure, not a
# service) - the Literal is the whole constraint; _SERVICE_STATE
# starts empty and only records what has already been restarted. search_runbook
# stays free-text - constraining it would defeat the point of a search tool.

class SearchRunbookInput(BaseModel):
    """Search the runbook corpus for steps relevant to an ops issue."""

    query: str = Field(..., description="The ops issue or symptom to search for.")
    service: str = Field("", description="The affected service, if known, e.g. billing-api.")


class SearchRunbookOutput(BaseModel):
    """Up to 2 hits, each `{title, step, source}`. `hits` is empty when
    nothing in the corpus matches - that's a valid result, not an error."""

    success: bool
    service: str
    query: str
    hits: list[dict[str, str]]


class RestartServiceInput(BaseModel):
    """Restart a service. Side-effecting - always requires human approval before it runs."""

    service: Literal["billing-api", "payments-worker", "search-index"] = Field(
        ..., description="The service to restart."
    )


class RestartServiceOutput(BaseModel):
    """`restart_count`/`last_restarted` come from tools.py's in-memory
    _SERVICE_STATE - real state that persists for the process's lifetime,
    not a log line."""

    success: bool
    service: str
    restarted: bool
    restart_count: int
    last_restarted: str
