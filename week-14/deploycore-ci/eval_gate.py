"""Eval gate - the CI deploy gate. Runs before build/deploy; exits non-zero on regress.

    python eval_gate.py

Loads the golden set, runs every case through the same answer path the service
ships (a live model call, so it needs OPENAI_API_KEY and costs a few cents), prints a
per-case log, and exits 1 if the pass rate falls below EVAL_THRESHOLD - or 2 if it
could not score at all (API error, torn golden set). Any non-zero exit makes the
`build` and `deploy` jobs ineligible - see `.github/workflows/ci.yml`.

The scoring lives in `app/eval.py`; this file is only the CLI wrapper that turns a
scorecard into an exit code, because an exit code is the one thing GitHub Actions
actually understands.
"""
from __future__ import annotations

import logging
import sys

from app.eval import run_eval

logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s - %(message)s")


def main() -> int:
    try:
        report = run_eval()
    except Exception as exc:
        # Exit 2 = INCONCLUSIVE. CI still blocks, but 'the model was unreachable' is
        # not 'quality regressed' - and a gate that cannot tell them apart is not a
        # trustworthy merge blocker.
        print(f"EVAL GATE INCONCLUSIVE - could not score: {type(exc).__name__}: {exc}")
        return 2

    for case in report.cases:
        print(
            f"  [{'PASS' if case.passed else 'FAIL'}] {case.id:<20}"
            f" grounded={case.groundedness:.2f} markers_ok={case.markers_ok}"
        )

    print(
        f"\neval pass rate: {report.pass_rate:.2f} ({report.passed}/{report.total})"
        f"  threshold: {report.threshold:.2f}"
        f"  model={report.model}  prompt={report.prompt_version}"
    )
    if not report.gate_passed:
        print("EVAL GATE FAILED - deploy blocked.")
        return 1
    print("EVAL GATE PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
