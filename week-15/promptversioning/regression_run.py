"""Prompt-regression gate - the command CI runs on every prompt change.

    python regression_run.py                 # tests the active prompt version
    python regression_run.py classify@v1     # test a specific version (e.g. in a PR)

It scores the prompt with the REAL pinned model - the same `llm.complete` call that
`/regression-check` makes - so what CI measures is what production will answer. It reads
the key from `.env` locally and from a repository secret in CI. Exit code is the gate:

    0  gate passed
    1  gate failed - the score is below the threshold
    2  the tag you asked for does not exist (or more than one tag was given)
    3  could not score - no key, bad settings or golden set, or the model is unreachable

Exit 2 and 3 matter. A gate that silently scored a DIFFERENT prompt from the one under
review and reported PASS would be worse than no gate at all, so a tag that does not exist is
refused - here with exit 2, and over HTTP (`/classify`, `/regression-check`) with a 404. And
an outage is not a regression: it gets its own code, so a red build says which one happened.
"""
from __future__ import annotations

import sys

from pydantic import ValidationError

from app import llm
from app.config import get_settings
from app.regression import run_regression
from app.registry import list_versions


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) > 1:       # gating two tags silently as one would be a green nobody asked for
        print("usage: python regression_run.py [prompt-tag]  (one tag at a time)", file=sys.stderr)
        return 2
    # The gate scores with the real model, so it needs the real key - and says so, rather
    # than quietly scoring with something else. No key is "could not score" (3), never a pass.
    try:
        settings = get_settings()
    except ValidationError as exc:
        fields = {str(e["loc"][0]).lower() for e in exc.errors() if e.get("loc")}
        if "openai_api_key" in fields:
            print("no OPENAI_API_KEY - the gate scores with the real model and needs a key "
                  "(.env locally, a repository secret in CI)", file=sys.stderr)
        else:
            print("invalid settings: %s" % "; ".join(
                "%s: %s" % (".".join(map(str, e["loc"])), e["msg"]) for e in exc.errors()),
                file=sys.stderr)
        return 3

    known = dict(list_versions())
    tag = argv[0] if argv else settings.active_prompt_version
    if tag not in known:
        print("unknown prompt version: %s" % tag, file=sys.stderr)
        print("available: %s" % ", ".join(known), file=sys.stderr)
        return 2

    try:
        report = run_regression(tag, llm.complete)      # the same call /regression-check makes
    except FileNotFoundError as exc:                    # not an outage - the ruler is missing
        print("could not score %s: golden set not found (%s)" % (tag, exc), file=sys.stderr)
        return 3
    except Exception as exc:                            # outage, auth, or a malformed golden set
        print("could not score %s: model call failed (%s)" % (tag, exc), file=sys.stderr)
        return 3

    print("prompt   : %s (sha %s)" % (report.prompt_version, report.prompt_sha))
    print("model    : %s" % settings.openai_model)
    print("golden   : %d cases (hash %s)" % (report.total, report.golden_set_hash))
    print("score    : %d/%d = %s  (threshold %s)" % (
        report.passed, report.total, report.score, report.threshold))
    print("GATE     : %s" % ("PASS" if report.gate_passed else "FAIL"))
    return 0 if report.gate_passed else 1


if __name__ == "__main__":
    sys.exit(main())
