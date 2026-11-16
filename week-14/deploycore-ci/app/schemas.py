"""Pydantic models for every interface in DeployCore."""
from __future__ import annotations

from pydantic import BaseModel, Field


# ── Request shapes ────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str


# ── Response shapes ───────────────────────────────────────────────────────────

class Citation(BaseModel):
    marker: str
    source: str


class AskResponse(BaseModel):
    """Every answer carries the two identifiers a CI-gated service must expose:
    which model produced it, and which prompt version was in force."""
    answer: str
    model: str
    prompt_version: str
    groundedness: float = Field(ge=0.0, le=1.0)
    latency_ms: int
    citations: list[Citation] = Field(default_factory=list)


class VersionInfo(BaseModel):
    """The provenance triple the pipeline stamps and an incident responder reads."""
    prompt_version: str
    model: str
    git_sha: str


# ── Eval gate shapes ──────────────────────────────────────────────────────────

class EvalCaseResult(BaseModel):
    """One golden-set case, scored. `passed` is what the pass rate counts."""
    id: str
    question: str
    groundedness: float
    markers_ok: bool
    grounded_ok: bool
    passed: bool


class EvalReport(BaseModel):
    """The scorecard the gate turns into an exit code.

    `gate_passed` is the whole point: a build can have every unit test green and
    still fail here, because this measures the answers rather than the code.
    """
    model: str
    prompt_version: str
    threshold: float
    pass_rate: float
    passed: int
    total: int
    gate_passed: bool
    cases: list[EvalCaseResult] = Field(default_factory=list)
