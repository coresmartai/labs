"""Pydantic models for every interface in DeployCore."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

#: The lifecycle every job moves through:
#:
#:     queued -> started -> done
#:                  |
#:                  +----> retrying -> started -> ... -> dead_letter
#:
#: `failed` is the no-retry terminal state (INGEST_INLINE=true has no queue behind
#: it). `dead_letter` is the poison-message terminal state: every retry was spent
#: and the job is now waiting for a human rather than for another attempt.
JobState = Literal["queued", "started", "retrying", "done", "failed", "dead_letter"]


# ── Request shapes ────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str
    #: CUSTOM span attribute. Bounded cardinality on purpose - "the ten users
    #: costing the most" is the query cost attribution exists to answer.
    user_id: str = "anon"


class IngestRequest(BaseModel):
    """Kick off a background ingestion of a document corpus."""
    corpus: str = Field("runbooks", min_length=1)
    documents: int = Field(12, ge=1, le=500)


class BatchEvalRequest(BaseModel):
    """The nightly eval, on demand. Same queue, same worker, same retry policy."""
    sample: int = Field(5, ge=1, le=1_000)


# ── Trace shapes (a real OpenTelemetry ReadableSpan, serialised) ──────────────

class Span(BaseModel):
    """One real OTel span. The ids are what make this a tree and not a list: every
    span in a request shares one ``trace_id``, and ``parent_span_id`` points at the
    span that started it."""
    name: str
    duration_ms: int
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)


# ── Answer shapes (POST /ask) ─────────────────────────────────────────────────

class Citation(BaseModel):
    marker: str
    source: str


class AskResponse(BaseModel):
    """The answer plus the cost-and-quality metrics the trace carries and the UI
    reads: which model, which prompt version, what it cost, how grounded it was, and
    the real OTel span tree for this one request."""
    answer: str
    model: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    groundedness: float = Field(ge=0.0, le=1.0)
    latency_ms: int
    citations: list[Citation] = Field(default_factory=list)
    trace: list[Span] = Field(default_factory=list)


class VersionInfo(BaseModel):
    """The provenance triple the pipeline stamps and an incident responder reads."""
    prompt_version: str
    model: str
    git_sha: str


# ── Response shapes ───────────────────────────────────────────────────────────

class JobStatus(BaseModel):
    job_id: str
    kind: str
    state: JobState
    progress: int = Field(0, ge=0, le=100)
    attempts: int = 0
    result: dict[str, Any] | None = None
    error: str | None = None


class QueueStats(BaseModel):
    """The two numbers you actually watch in production.

    `depth` growing while workers are idle is a SCALING signal. `dead_letter`
    growing is a CORRECTNESS signal - jobs are dying, and no amount of extra
    workers will fix that.
    """
    backend: str
    depth: int
    workers: int
    queued: int
    started: int
    retrying: int
    done: int
    failed: int
    dead_letter: int
    indexed_documents: int


class DeadLetterItem(BaseModel):
    job_id: str
    kind: str
    attempts: int
    error: str
