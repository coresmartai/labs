"""Model-upgrade gate - A/B the production pin against the candidate on the frozen test set.

    python eval_run.py            # real A/B, exits non-zero unless the verdict allows a promote

It scores BOTH models live, through `upgrade.live_predict` - the same call `/upgrade-check`
makes - so the verdict is a measurement, not something written into the code. It reads the key
from `.env` locally and from a repository secret in CI. Exit code is the gate:

    0  promote or hold  - the candidate is not clearly worse
    1  rollback-risk    - the candidate regressed past the tolerance; do not promote
    3  could not score  - no key or bad settings, no candidate model set, a model could not
                          be reached or gave no answer, or the frozen set is unusable

Exit 3 matters: an outage, or a candidate id that does not resolve, is not a verdict about
the candidate. It gets its own code, so a red build always says which of the two happened.
"""
from __future__ import annotations

import sys

from pydantic import ValidationError

from app import upgrade
from app.config import get_settings


def main() -> int:
    # The gate scores with real models, so it needs the real key - and says so, rather than
    # quietly scoring with something else. No key is "could not score" (3), never a verdict.
    try:
        s = get_settings()
    except ValidationError as exc:
        fields = {str(e["loc"][0]).lower() for e in exc.errors() if e.get("loc")}
        if "openai_api_key" in fields:
            print("no OPENAI_API_KEY - the gate scores with the real models and needs a key "
                  "(.env locally, a repository secret in CI)", file=sys.stderr)
        else:                                   # a bad value is not a missing key - say which
            print("invalid settings: %s" % "; ".join(
                "%s: %s" % (".".join(map(str, e["loc"])), e["msg"]) for e in exc.errors()),
                file=sys.stderr)
        return 3

    # Run the gate against the REAL model ids from config, not the words "baseline" and
    # "candidate". A report that does not name the models it scored is not evidence - you
    # cannot paste it into the decision log and know six months later what you compared.
    try:
        cases = upgrade.load_frozen_set()
        report = upgrade.run_ab(s.openai_model, s.candidate_model, upgrade.live_predict,
                                cases=cases)
    except Exception as exc:                    # no model, bad id, outage, empty/malformed set
        print("could not score: %s" % exc, file=sys.stderr)
        return 3

    print("frozen set: %d cases (hash %s)" % (report.frozen_set_size, report.frozen_set_hash))
    print("baseline : %s  %d/%d = %s" % (
        report.baseline.model, report.baseline.passed, report.baseline.total, report.baseline.score))
    print("candidate: %s  %d/%d = %s" % (
        report.candidate.model, report.candidate.passed, report.candidate.total, report.candidate.score))
    for label, score in (("baseline", report.baseline), ("candidate", report.candidate)):
        if score.served_models:              # what the provider says it ran, not what we asked for
            print("  served : %-9s %s" % (label, ", ".join(score.served_models)))
    print("scoring prompt: sha %s" % report.scoring_prompt_sha)
    print("delta    : %s  (tolerance %s)" % (report.delta, report.tolerance))
    # Name the cases that moved. A delta on its own tells you something changed; only the
    # rows tell you whether it was one case you cannot ship or ten you can live with.
    regressed = [r for r in report.results if r.regressed]
    if regressed:
        print("regressed: %d case(s) the baseline got right and the candidate did not" %
              len(regressed))
        for r in regressed:
            print("   - expected %-8s got %-8s | %s" % (
                r.expected, r.candidate_prediction, r.input[:58]))
    print("VERDICT  : %s" % report.verdict)
    print("rollback trigger: %s" % report.rollback_trigger)
    return 0 if report.verdict in ("promote", "hold") else 1


if __name__ == "__main__":
    sys.exit(main())
