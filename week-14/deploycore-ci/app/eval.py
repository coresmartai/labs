"""The eval harness behind the CI deploy gate.

An adversarial eval harness reduced to its smallest useful form and mounted as a
merge requirement: load a golden set, run every case through the same answer path
the service ships, score it, and report a pass rate against a threshold.

The distinction that matters:

    unit tests  ->  "the code runs"
    eval gate   ->  "the answers are still good enough to ship"

A build can have every unit test green and a 0.60 pass rate. Only the gate stops
that build from reaching users.

The SCORER is deliberately cheap and deterministic - no judge model, no network, no
key. Generating the answers is not: run_eval calls the live model once per case, so a
gate run costs a few cents. An LLM-as-judge is the richer version of the scorer, for a
golden set too large or too subjective for a rule-based score.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from app.config import get_settings
from app.llm import answer_question
from app.schemas import EvalCaseResult, EvalReport

logger = logging.getLogger(__name__)

PKG_ROOT = Path(__file__).parent.parent


def score_groundedness(text: str, citations: list[dict]) -> float:
    """Cheap, deterministic stand-in for a groundedness judge.

    It READS THE ANSWER TEXT: (a) every citation we hold appears as a marker in
    the answer, and (b) the answer's sentences carry those markers rather than
    one marker tacked on at the end. Strip the markers out and this scores 0.0 -
    the score is a function of the text, not of the citation objects we hold.

    (a) is free on both shipped paths: app/llm.py builds the citation list FROM
    the markers in the text, so coverage is always 1.0 and 0.95 is this scorer's
    ceiling. Pass a golden case's expected markers in and (a) starts earning.
    """
    if not citations:
        return 0.0
    # A live model often writes the marker just AFTER the sentence's period
    # ("...to fail. [1]"). That marker still belongs to the claim it follows, so
    # reattach it before the period - placement must not change which sentence a
    # citation is credited to: "...to fail. [1]" -> "...to fail [1].".
    text = re.sub(r"\.\s*(\[\d+\](?:\s*\[\d+\])*)", r" \1.", text)
    markers = [c["marker"] for c in citations]
    present = [m for m in markers if m in text]
    if not present:
        return 0.0
    coverage = len(present) / len(markers)
    sentences = [s for s in re.split(r"(?<=\.)\s+", text.strip()) if s.strip()]
    if not sentences:
        return 0.0
    cited = sum(1 for s in sentences if any(m in s for m in present))
    density = cited / len(sentences)
    return round(min(1.0, 0.45 + 0.5 * coverage * density), 2)


def load_golden_set(path: str | Path | None = None) -> list[dict]:
    """Load the golden set (JSONL). Every case names the id it will be reported as."""
    p = Path(path or get_settings().golden_set_path)
    if not p.is_absolute():
        p = PKG_ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"golden set not found at {p}")
    cases = []
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError as exc:
            # Fail loudly, not silently: a golden set that quietly shrinks from 5 cases
            # to 4 changes the pass rate with nobody noticing.
            raise ValueError(f"{p} line {i}: not valid JSON - {exc.msg}") from None
    return cases


def run_eval() -> EvalReport:
    """Score every golden-set case and build the scorecard.

    Returns the report; it never exits or raises on a failing gate - turning the
    report into an exit code is ``eval_gate.py``'s job, and returning it as JSON is
    ``GET /eval``'s.
    """
    settings = get_settings()
    cases = load_golden_set()

    results: list[EvalCaseResult] = []
    for case in cases:
        out = answer_question(case["question"])
        grounded = score_groundedness(out["answer"], out["citations"])
        markers_ok = all(m in out["answer"] for m in case["expect_markers"])
        grounded_ok = grounded >= case["min_groundedness"]
        results.append(
            EvalCaseResult(
                id=case["id"],
                question=case["question"],
                groundedness=grounded,
                markers_ok=markers_ok,
                grounded_ok=grounded_ok,
                passed=markers_ok and grounded_ok,
            )
        )

    passed = sum(r.passed for r in results)
    rate = round(passed / len(results), 4) if results else 0.0
    report = EvalReport(
        model=settings.openai_model,
        prompt_version=settings.prompt_version,
        threshold=settings.eval_threshold,
        pass_rate=rate,
        passed=passed,
        total=len(results),
        gate_passed=rate >= settings.eval_threshold,
        cases=results,
    )
    log = logger.info if report.gate_passed else logger.warning
    log(
        "eval %s rate=%.2f threshold=%.2f model=%s prompt=%s",
        "PASSED" if report.gate_passed else "FAILED",
        report.pass_rate, report.threshold, report.model, report.prompt_version,
    )
    return report
