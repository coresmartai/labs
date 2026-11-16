"""Model-upgrade checker - frozen test set + A/B between the production pin and a candidate.

When a provider deprecates your pin (or a shinier model lands), you do NOT swap the
string in config and pray. You run both versions against a FROZEN test set - a golden
set that cannot change between runs - and compare scores. At least as good: promote. A dip
inside the tolerance: hold, and a human makes the call. Worse than that: rollback-risk.

The frozen set's hash is stamped into every report. If the hash differs between two
runs, the comparison is meaningless and you know the set was tampered with.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Callable

from app import llm
from app.config import get_settings
from app.schemas import ModelScore, UpgradeCaseResult, UpgradeReport

logger = logging.getLogger(__name__)


SEVERITY_LEVELS = ("low", "medium", "high", "critical")


def load_frozen_set(path: str | None = None) -> list[dict]:
    """Load the golden cases. Each case is {input, expected_severity}.

    A malformed set is refused here, before any model call: a case with no label would crash
    mid-run and read as a provider failure, and a label outside the four levels would score
    both models 0 - delta 0, "promote". A broken ruler is a config error, never a verdict.
    """
    settings = get_settings()
    p = Path(__file__).parent.parent / (path or settings.frozen_test_set_path)
    cases = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        raise ValueError(f"frozen set {p.name} must be a JSON list of cases")
    for i, case in enumerate(cases):
        if not (isinstance(case, dict) and isinstance(case.get("input"), str)
                and case.get("expected_severity") in SEVERITY_LEVELS):
            raise ValueError(f"frozen set {p.name}, case {i}: needs a text 'input' and an "
                             f"'expected_severity' of {'/'.join(SEVERITY_LEVELS)}")
        # TODO(TASK 2): an optional "weight" must be an int 1, 2 or 3; refuse anything else.
        logger.info("loaded frozen test set: %d cases from %s", len(cases), p.name)
    return cases


# Every level is DEFINED, not just named. A bare "classify the severity" leaves each
# boundary to the model's own judgment, and the gate then measures whose judgment happens
# to match the labels - not which model is better at the task.
SCORING_PROMPT = (
    "Classify the incident severity as exactly one word: low, medium, high, or critical.\n"
    "- critical: a core service is down for everyone, data is being lost, or customer data "
    "may be exposed.\n"
    "- high: a core user-facing path is badly degraded, or customer-visible work is delayed "
    "by hours.\n"
    "- medium: something is failing or degraded, but retries, redundancy or a small blast "
    "radius contain it - it still needs a fix.\n"
    "- low: cosmetic only, or already resolved with no impact. If anything is still failing, "
    "stale or degraded, it is at least medium.\n"
    "Incident: {text}"
)
# Stamped on every report next to the frozen-set hash: the hash pins the cases, this pins the
# question. Edit the prompt and the SHA changes, so the two reports are no longer comparable.
SCORING_PROMPT_SHA = hashlib.sha256(SCORING_PROMPT.encode("utf-8")).hexdigest()[:12]


def live_predict(text: str, model: str) -> str:
    """Ask a REAL model for one case's severity - the call both `/upgrade-check` and the CLI
    gate (`eval_run.py`) make, so what CI measures is what production would answer. The answer
    carries the id the provider served (see `llm.ModelText`)."""
    return llm.complete(SCORING_PROMPT.replace("{text}", text), model=model)


def frozen_set_hash(cases: list[dict]) -> str:
    """Stable hash of the frozen set - proves it did not change between A/B runs."""
    canonical = json.dumps(cases, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


_SEVERITY_PREFIX = re.compile(r"^severity\s*[:=-]\s*")


def _severity(raw: str) -> str:
    """The label a model answered, forgiving only what does not change the answer.

    Case, surrounding whitespace, quotes, markdown emphasis, trailing punctuation and a
    "severity:" prefix are formatting - "High." and "**severity: high**" both answer high.
    Anything else is kept as written and scores as wrong: "high, maybe critical" is not an
    answer, and a gate that guessed what the model meant would stop measuring the model.
    """
    text = raw.strip().lower().strip("\"'`*_ ")
    return _SEVERITY_PREFIX.sub("", text).strip("\"'`*_ .,;:!")


def _run_model(model: str, cases: list[dict],
               predict: Callable[[str, str], str]) -> tuple[ModelScore, list[str]]:
    """Run one model over the frozen set. Returns its score AND every prediction.

    The predictions come back alongside the score so the report can show the two models
    case by case; a delta with no rows behind it is a number you cannot act on.
    """
    answers = [predict(case["input"], model) for case in cases]
    # What the provider says it ran. One id for a pin; for an alias, more than one means it
    # moved mid-run. A stand-in predict returns plain text, so this stays empty in tests.
    served = sorted({s for s in (getattr(a, "served_model", None) for a in answers) if s})
    predictions = [_severity(a) for a in answers]
    passed = sum(1 for case, got in zip(cases, predictions)
                 if got == case["expected_severity"])
    # TODO(TASK 2): score by weight (a case with no weight counts 1), not by case count.
    score = passed / len(cases) if cases else 0.0
    logger.info("model=%s scored %d/%d (%.3f)", model, passed, len(cases), score)
    return (ModelScore(model=model, passed=passed, total=len(cases), score=round(score, 3),
                       served_models=served),
            predictions)


def run_ab(
    baseline_model: str,
    candidate_model: str,
    predict: Callable[[str, str], str],
    cases: list[dict] | None = None,
) -> UpgradeReport:
    """A/B the two models on the frozen set and return a promote/hold/rollback verdict.

    `predict(input, model)` is injected so tests run with no network; in production
    main.py passes a thin adapter over app/llm.py.
    """
    settings = get_settings()
    # Two real model ids or no comparison. An empty one would otherwise fall through to a
    # default somewhere downstream and quietly score a model against itself.
    for role, model in (("baseline", baseline_model), ("candidate", candidate_model)):
        if not model.strip():
            raise ValueError(f"no {role} model to score")
    cases = cases if cases is not None else load_frozen_set()
    # An empty set scores 0/0 for both models, delta 0 - which the verdict below would read
    # as "promote". A gate that recommends promotion having scored nothing is the one answer
    # it must never give, so refuse instead.
    if not cases:
        raise ValueError("the frozen test set is empty - there is nothing to compare")

    baseline, base_preds = _run_model(baseline_model, cases, predict)
    candidate, cand_preds = _run_model(candidate_model, cases, predict)
    delta = round(candidate.score - baseline.score, 3)

    results = []
    for case, got_base, got_cand in zip(cases, base_preds, cand_preds):
        base_ok = got_base == case["expected_severity"]
        cand_ok = got_cand == case["expected_severity"]
        results.append(UpgradeCaseResult(
            input=case["input"], expected=case["expected_severity"],
            baseline_prediction=got_base, candidate_prediction=got_cand,
            baseline_correct=base_ok, candidate_correct=cand_ok,
            # The row that decides a rollout: the baseline handled it, the candidate does not.
            regressed=base_ok and not cand_ok,
        ))

    # TODO(TASK 2): any regressed case with weight >= settings.veto_weight vetoes the
    # upgrade (rollback-risk), whatever the delta. Report those inputs in vetoed_by.
    vetoed_by: list[str] = []

    if delta >= 0:
        verdict = "promote"
    elif delta >= -settings.upgrade_regression_tolerance:
        verdict = "hold"            # within tolerance - needs a human call, do not auto-ship
    else:
        verdict = "rollback-risk"   # real regression - keep the baseline pinned

    logger.info("upgrade verdict=%s delta=%.3f tolerance=%.3f", verdict, delta,
                settings.upgrade_regression_tolerance)
    return UpgradeReport(
        baseline=baseline,
        candidate=candidate,
        delta=delta,
        tolerance=settings.upgrade_regression_tolerance,
        verdict=verdict,
        frozen_set_size=len(cases),
        frozen_set_hash=frozen_set_hash(cases),
        scoring_prompt_sha=SCORING_PROMPT_SHA,
        # Stamped on every report, so the rollback trigger is decided before the rollout
        # rather than argued during the incident. Copy it into UPGRADE_DECISION_LOG.md.
        rollback_trigger=settings.rollback_trigger,
        results=results,
        weighted=False,                # TODO(TASK 2)
        vetoed_by=vetoed_by,
    )
