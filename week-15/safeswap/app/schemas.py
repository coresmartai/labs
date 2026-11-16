"""Pydantic models - every wire contract and internal data shape for ReliabilityKit.

The schemas ARE the reliability story:
  - `RootCause` is the four-leaf hallucination decision tree, frozen as an enum.
  - `ExtractedFields` is the enforced output contract the generation endpoint must satisfy.
  - `Diagnosis`, `EnforcementResult`, and `UpgradeReport` are the structured outputs the
    three toolkit endpoints return.
"""
from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints


# ── The four root causes (the decision tree, frozen as an enum) ──────────────────

class RootCause(str, Enum):
    """The four root causes of a 'hallucination' - each has a different fix."""

    RETRIEVAL_GAP = "retrieval_gap"        # right model, wrong documents in context
    PROMPT_AMBIGUITY = "prompt_ambiguity"  # instruction underspecified
    MODEL_MISMATCH = "model_mismatch"      # model not capable of the task
    PARSING_FAILURE = "parsing_failure"    # output not structured as expected
    MEMORY_STALE = "memory_stale"          # TASK 1: right answer for an out-of-date state


# ── /diagnose - the hallucination debugger ──────────────────────────────────────

class DiagnoseRequest(BaseModel):
    """Signals an engineer can read off a single bad production response.

    The debugger needs evidence, not vibes. Each field is something you can check
    in a trace without guessing.
    """

    output_parsed: bool = Field(
        ..., description="Did the response parse into the expected schema?"
    )
    retrieval_hits: int = Field(
        ..., ge=0, description="How many documents the retriever returned for this query."
    )
    top_score: float = Field(
        ..., ge=0.0, le=1.0, description="Similarity score of the best retrieved chunk."
    )
    claim_supported_by_context: bool = Field(
        ..., description="Is the wrong claim actually present in the retrieved context?"
    )
    instruction_is_specific: bool = Field(
        ..., description="Does the prompt name the exact output and constraints?"
    )
    stronger_model_succeeds: bool = Field(
        ..., description="Does a stronger model get this same input right (capability test)?"
    )
    # TASK 1: the memory tell - the same question, asked in a fresh session with no prior
    # turns, comes back right. Defaults to False so existing callers keep their behaviour.
    fresh_session_correct: bool = Field(
        False, description="Does the same question get the right answer in a fresh session?"
    )


class Diagnosis(BaseModel):
    root_cause: RootCause
    confidence: float = Field(ge=0.0, le=1.0)
    diagnostic_test: str            # the one check that confirms this root cause
    recommended_fix: str            # the layer-appropriate fix
    layer: str                      # which of Model / Retrieval / Tool / Memory owns it


# ── /generate - Pydantic enforcement + parsing-fallback ladder ──────────────────

class GenerateRequest(BaseModel):
    # Trimmed BEFORE the length check, so "   " is a 422 like "" - a blank incident never
    # reaches (or pays for) a model call.
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        ..., description="Raw text to extract fields from.")
    force_fallback: bool = Field(
        default=False,
        description="Demo switch: make the first parse attempt fail to exercise the ladder.",
    )
    # TASK 4: a stable key (user or session id) the canary router hashes, so one caller
    # always lands on the same arm. None = route on the text itself.
    request_key: str | None = None


class ExtractedFields(BaseModel):
    """The enforced output contract. If the model can't produce this, we don't ship text."""

    summary: str = Field(..., min_length=1)
    severity: str = Field(..., pattern="^(low|medium|high|critical)$")
    action_required: bool


class EnforcementResult(BaseModel):
    ok: bool
    data: ExtractedFields | None = None
    rung: str                       # which rung of the ladder produced the result
    attempts: int
    model: str
    prompt_version: str
    prompt_sha: str = ""          # first-12-hex SHA of the active prompt template
    circuit_open: bool = False
    error: str | None = None


# ── /upgrade-check - frozen test set + A/B between two model versions ───────────

class UpgradeCheckRequest(BaseModel):
    baseline_model: str | None = None     # defaults to settings.openai_model
    candidate_model: str | None = None    # defaults to settings.candidate_model
    # TASK 3: the ruler you expect. If either differs from what would be scored, the run is
    # refused (409) before any model call - two runs on different rulers are not comparable.
    expect_frozen_set_hash: str | None = None
    expect_scoring_prompt_sha: str | None = None
    # TASK 5: append this run to the decision log.
    log: bool = False


class ModelScore(BaseModel):
    model: str                      # the id REQUESTED - for an alias, not proof of what ran
    passed: int
    total: int
    score: float                    # passed / total over the FROZEN set
    served_models: list[str] = []   # the ids the provider reported serving; empty with a stand-in


class UpgradeCaseResult(BaseModel):
    """One frozen-set case, answered by BOTH models.

    The aggregate scores say whether to promote. These rows say *why* - which is the
    difference between a number you trust and a number you argue about. A 0.9 vs 1.0
    delta could be one catastrophic miss or ten harmless ones, and only the rows know.
    """

    input: str
    expected: str
    baseline_prediction: str
    candidate_prediction: str
    baseline_correct: bool
    candidate_correct: bool
    regressed: bool                 # baseline got it right and the candidate did not


class UpgradeReport(BaseModel):
    baseline: ModelScore
    candidate: ModelScore
    delta: float                    # candidate.score - baseline.score
    tolerance: float
    verdict: str                    # "promote" | "hold" | "rollback-risk"
    frozen_set_size: int
    frozen_set_hash: str            # proves the test set did not change between runs
    scoring_prompt_sha: str | None = None   # the question the models were asked, hashed like the set
    weighted: bool = False              # TASK 2: scores are weight-sums, not case counts
    vetoed_by: list[str] = []           # TASK 2: high-weight cases that regressed
    rollback_trigger: str           # the metric+threshold that halts the canary, decided up front
    results: list[UpgradeCaseResult] = []   # per-case, both models - the evidence behind the delta


# ── /prompts - the versioned prompt registry ────────────────────────────────────

class PromptRecord(BaseModel):
    tag: str                        # e.g. "extract@v3"
    sha: str                        # content hash - the regression CI keys off this
    active: bool
