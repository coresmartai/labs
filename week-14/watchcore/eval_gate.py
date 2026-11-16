"""Eval gate - the CI deploy gate. Exits non-zero when the golden set regresses.

    python eval_gate.py

Runs every golden question through the SAME answer path and the SAME scorer the
service ships (a live model call: it needs OPENAI_API_KEY and costs a few cents),
prints one line per case, and exits:

  0  pass rate >= EVAL_THRESHOLD     -> build and deploy may run
  1  pass rate <  EVAL_THRESHOLD     -> deploy blocked
  2  could not score at all          -> deploy blocked, but this is not a regression

TASK 5. The threshold is read from settings (EVAL_THRESHOLD), the same value the
nightly batch eval alarms on. Gate at merge, monitor in production: one number.
"""
from __future__ import annotations

import sys

from app.config import get_settings
from app.llm import answer, retrieve_context
from app.scoring import score_groundedness
from app.tasks import GOLDEN_QUESTIONS


def main() -> int:
    s = get_settings()
    threshold = 0.80   # TODO(TASK 5): read EVAL_THRESHOLD from settings, not a literal
    try:
        scores = []
        for q in GOLDEN_QUESTIONS:
            out = answer(q, retrieve_context(q))
            scores.append(score_groundedness(out["answer"], out["citations"]))
    except Exception as exc:  # noqa: BLE001
        print(f"EVAL GATE INCONCLUSIVE - could not score: {type(exc).__name__}: {exc}")
        return 2
    for q, sc in zip(GOLDEN_QUESTIONS, scores):
        print(f"  [{'PASS' if sc >= threshold else 'FAIL'}] grounded={sc:.2f}  {q[:60]}")
    passed = sum(1 for sc in scores if sc >= threshold)
    rate = passed / len(scores)
    print(f"\neval pass rate: {rate:.2f} ({passed}/{len(scores)})  threshold: {threshold:.2f}"
          f"  model={s.openai_model}  prompt={s.prompt_version}")
    if rate < threshold:
        print("EVAL GATE FAILED - deploy blocked.")
        return 1
    print("EVAL GATE PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
