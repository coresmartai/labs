"""A deterministic stand-in for the two models - for the unit tests ONLY.

The gate itself (`eval_run.py`, `/upgrade-check`, the notebook) always scores with the real
models, because a stand-in can only ever repeat what we decided the model does. This
one exists so `pytest` checks the WIRING - the report, the verdict arithmetic, the exit codes -
with no key and no network.

It is a test fixture, and it says what it is: the candidate is written to miss exactly one
case, so the suite proves the gate catches a one-row regression. It is not evidence about any
real model, and nothing outside tests/ may use it.
"""
from __future__ import annotations

_CRITICAL = ("100%", "all authentication is down", "pii", "unencrypted")
_HIGH = ("latency", "p99", "backing up", "delayed by two hours")
_LOW = ("typo", "tooltip", "late but completed", "12 minutes late")


def baseline_stub(text: str) -> str:
    t = text.lower()
    if any(k in t for k in _CRITICAL):
        return "critical"
    if any(k in t for k in _HIGH):
        return "high"
    if any(k in t for k in _LOW):
        return "low"
    return "medium"


def candidate_stub(text: str) -> str:
    # The fixture's one deliberate regression: the stale-search case, medium -> low.
    if "search index is 30 minutes stale" in text.lower():
        return "low"
    return baseline_stub(text)


def make_predict(candidate_model: str):
    """A `predict(text, model)` that answers as the candidate for `candidate_model`, else baseline."""
    def predict(text: str, model: str) -> str:
        return candidate_stub(text) if model == candidate_model else baseline_stub(text)
    return predict
