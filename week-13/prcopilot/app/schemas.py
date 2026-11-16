"""Pydantic models for PRCopilot's request, frame-payload and tool contracts.

PRCopilot is Project 26: the WorkbenchAI shell from Project 25, pointed at a
pull request instead of a runbook corpus. Same four frame types, same gate,
same feedback loop; different tools, and five tasks that harden it.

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
    # TASK 5: why the reviewer said no. Optional on approve, and the most useful
    # field in the whole system on deny.
    reason: str | None = None


class Feedback(BaseModel):
    message_id: str
    question: str
    answer: str
    rating: Literal["up", "down"]
    correction: str | None = None


# ── Stream frame payloads (the contract the UI switches on) ───────────────────

class Citation(BaseModel):
    marker: str            # e.g. "[1]"
    source: str            # path#Lstart-Lend in the PR head, e.g. app/payments.py#L11-L26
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
    # TASK 3: when the action was parked (time.time()). /approve refuses an
    # action older than PENDING_TTL_SECONDS.
    created_at: float = 0.0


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
    origin: str = "prcopilot_online"   # TASK 5 adds "prcopilot_denial"


# ── Tool input/output shapes (validated by execute_tool in app/tools.py) ──────
# The model never sees a raw dict; it sees JSON Schema generated from the
# input models below. Three tools are read-only and run inline; one,
# post_review_comment, is side-effecting and always parked at the gate.

class ListChangedFilesInput(BaseModel):
    """List the files this pull request changes, with added and removed line counts."""


class ListChangedFilesOutput(BaseModel):
    success: bool
    pr_number: int
    title: str
    files: list[dict[str, Any]]


class ReadDiffInput(BaseModel):
    """Read the diff hunks for one changed file."""

    path: str = Field(..., description="A path exactly as list_changed_files returned it, e.g. app/payments.py.")


class ReadDiffOutput(BaseModel):
    """`hunks` is empty for a file the PR does not touch - a valid result, not an error."""

    success: bool
    path: str
    hunks: list[dict[str, Any]]


class ReadFileInput(BaseModel):
    """Read lines from a file in the PR's head snapshot, for context around a change."""

    path: str = Field(..., description="Repository-relative path, e.g. app/payments.py.")
    start_line: int = Field(1, ge=1, description="First line to return, 1-based.")
    end_line: int = Field(40, ge=1, description="Last line to return, inclusive.")


class ReadFileOutput(BaseModel):
    success: bool
    path: str
    start_line: int
    end_line: int
    lines: list[str]


class PostReviewCommentInput(BaseModel):
    """Post a review comment on a line of the pull request. Side-effecting - always requires human approval."""

    path: str = Field(..., description="The changed file the comment is about.")
    line: int = Field(..., ge=1, description="The line number in the new version of the file.")
    body: str = Field(..., min_length=1, description="The comment text, written for the PR author.")


class PostReviewCommentOutput(BaseModel):
    success: bool
    comment_id: str
    path: str
    line: int
    posted: bool
    comments_on_pr: int


class Metrics(BaseModel):
    """TASK 5: the two online signals an operator watches."""

    feedback_total: int
    thumbs_down_rate: float
    decisions_total: int
    denial_rate: float
