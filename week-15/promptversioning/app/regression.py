"""The regression harness - the heart of 'a prompt change is a deployment'.

Score a prompt version against a frozen golden set; if it scores below the threshold,
the gate fails and CI blocks the PR. `predict(text, template)` is injected: the CLI gate,
the endpoint and the notebook pass the real model (`llm.complete`); only the unit tests
pass a stand-in, so they can prove the wiring with no key and no network.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Callable

from app.config import get_settings
from app.registry import get_template, resolve, sha
from app.schemas import RegressionCaseResult, RegressionReport

logger = logging.getLogger(__name__)


def load_golden_set(path: str | None = None) -> list[dict]:
    settings = get_settings()
    p = Path(__file__).parent.parent / (path or settings.golden_set_path)
    return json.loads(p.read_text(encoding="utf-8"))


def golden_set_hash(cases: list[dict]) -> str:
    canonical = json.dumps(cases, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def run_regression(
    tag: str,
    predict: Callable[[str, str], str],
    cases: list[dict] | None = None,
    threshold: float | None = None,
) -> RegressionReport:
    """Run `tag` over the golden set and decide whether the gate passes.

    The tag is RESOLVED first - a tag that does not exist raises, it is never swapped for the
    active one - and the resolved tag is what the report carries. A report that names one
    prompt while carrying the SHA of another is not evidence, it is a lie with a hash
    attached - and this report is the artifact that ends up in the PR.
    """
    settings = get_settings()
    tag = resolve(tag)
    cases = cases if cases is not None else load_golden_set()
    threshold = settings.regression_threshold if threshold is None else threshold
    template = get_template(tag)

    results: list[RegressionCaseResult] = []
    passed = 0
    for case in cases:
        predicted = predict(case["text"], template).strip().lower()
        correct = predicted == case["expected_intent"]
        passed += int(correct)
        results.append(RegressionCaseResult(
            text=case["text"], expected=case["expected_intent"],
            predicted=predicted, correct=correct))

    score = round(passed / len(cases), 3) if cases else 0.0
    # A gate that scored nothing has proved nothing - an empty set can never pass, even
    # at threshold 0.
    gate_passed = len(cases) > 0 and score >= threshold
    logger.info("regression %s: %d/%d = %.3f (threshold %.2f) -> %s",
                tag, passed, len(cases), score, threshold,
                "PASS" if gate_passed else "FAIL")
    return RegressionReport(
        prompt_version=tag,
        prompt_sha=sha(tag),
        passed=passed,
        total=len(cases),
        score=score,
        threshold=threshold,
        gate_passed=gate_passed,
        golden_set_hash=golden_set_hash(cases),
        results=results,
    )
