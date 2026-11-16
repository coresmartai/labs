"""Pydantic models - wire contracts for the classifier and the regression gate."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

# The four intents the classifier maps every message to. A closed set, not free text -
# so a prompt change can be scored objectively against a golden set.
Intent = Literal["billing", "technical", "account", "other"]


class ClassifyRequest(BaseModel):
    # Trimmed BEFORE the length check, so "   " is a 422 like "" - a blank message never
    # reaches (or pays for) a model call.
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        ..., description="The customer message to classify.")
    version: str | None = None


class RegressionRequest(BaseModel):
    """The gate takes a prompt version and nothing else.

    The inputs come from the golden set, never from the caller - that is the point of a
    frozen set. So this endpoint gets its own body rather than borrowing ClassifyRequest,
    which would force every caller to post a `text` the gate then throws away.
    """

    version: str | None = None      # None -> score the active prompt version


class ClassifyResponse(BaseModel):
    intent: Intent
    model: str
    prompt_version: str         # the version we ACTUALLY served (resolved, never the bad tag)
    prompt_sha: str             # the deployed prompt's content hash - stamped on every response
    requested_version: str | None = None   # what the caller asked for; null = the active version


class PromptVersion(BaseModel):
    tag: str                    # e.g. "classify@v3"
    sha: str
    active: bool


class RegressionCaseResult(BaseModel):
    text: str
    expected: Intent
    predicted: str
    correct: bool


class RegressionReport(BaseModel):
    prompt_version: str
    prompt_sha: str
    passed: int
    total: int
    score: float
    threshold: float
    gate_passed: bool           # scored a non-empty set AND score >= threshold
    golden_set_hash: str        # proves the regression set did not change between runs
    results: list[RegressionCaseResult]
