"""In-process routing-quality gate - run the frozen routing set with a STUB model.

Two things every FinOps router owes you, and this gate checks both without a network call:

  1. Quality  - does the ROUTER (classifier + route-up safety valve) send each golden
                task to the tier it SHOULD?
                Route a complex task to the SLM and you save pennies to ship a wrong answer.
                Accuracy below `routing_quality_floor` exits non-zero - the gate blocks the change.
  2. Cost     - what does this workload cost under routing vs. all-frontier? The saving is a
                MEASURED number on the frozen set, and a saving below `routing_savings_floor`
                exits non-zero too: a tier re-pinned to a pricier model routes every task
                correctly and still blows the budget, and accuracy alone cannot see that.

    python eval_run.py            # routed vs all-frontier on a stub model; exits non-zero on a
                                  # routing or a cost regression

The exit code is the gate: non-zero means "do not ship this routing change".
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# The gate uses a stub model and makes no network calls, so a dummy key is fine, and it never
# touches the SRE bot's store, so an in-memory path satisfies the required DB_PATH.
os.environ.setdefault("OPENAI_API_KEY", "ci-stub-key")
os.environ.setdefault("DB_PATH", ":memory:")

from app.cache import get_cache
from app.config import get_settings
from app.cost import get_ledger
from app.router import _resolve_complexity, route
from app.schemas import LLMResult


def _stub_generate(prompt: str, model: str) -> LLMResult:
    """Deterministic stand-in for the LLM - token counts scale with prompt length."""
    return LLMResult(text="(stub answer)", prompt_tokens=max(1, len(prompt) // 4),
                     completion_tokens=60)


def _load_cases() -> list[dict]:
    p = Path(__file__).parent / get_settings().routing_eval_set_path
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    cases = _load_cases()
    get_cache().reset()
    get_ledger().reset()

    correct = 0
    for case in cases:
        # Score the RESOLVED tier - classification plus the route-up safety valve -
        # because that is what actually decides which model serves the request.
        predicted = _resolve_complexity(case["task"], None).complexity.value
        if predicted == case["expected_complexity"]:
            correct += 1
        else:
            print("  MISROUTE: expected %-7s got %-7s | %s"
                  % (case["expected_complexity"], predicted, case["task"][:60]))
        route(case["task"], _stub_generate)     # exercise the real pipeline for the cost figure

    accuracy = round(correct / len(cases), 3)
    floor = get_settings().routing_quality_floor
    savings_floor = get_settings().routing_savings_floor * 100      # the report's saved_pct is a %
    report = get_ledger().report()

    print("routing set : %d cases" % len(cases))
    print("accuracy    : %d/%d = %s  (floor %s)" % (correct, len(cases), accuracy, floor))
    print("by tier     : %s" % report.by_tier)
    print("cost        : $%.6f actual vs $%.6f all-frontier" %
          (report.total_cost_usd, report.baseline_cost_usd))
    print("saved       : $%.6f (%.1f%%)  (floor %g%%) - measured on this workload"
          % (report.saved_usd, report.saved_pct, savings_floor))
    failures = []
    if accuracy < floor:
        failures.append("accuracy %s below the %s floor" % (accuracy, floor))
    if report.saved_pct < savings_floor:
        failures.append("savings %.1f%% below the %g%% floor" % (report.saved_pct, savings_floor))
    print("VERDICT     : %s" % ("FAIL - " + "; ".join(failures) if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
