"""Smoke + contract tests for the prompt-versioning + regression-CI demo.

No real API calls, no network. The classifier endpoint is exercised with `app.llm.classify`
monkeypatched; the gate is exercised with `tests/stub_model.py` standing in for the model.
The stand-in lives HERE and nowhere else: the CLI gate, the endpoint and the notebook all
score with the real model. These tests check the wiring; the real model is the gate's job.
"""
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import llm
from app.config import Settings
from app.main import app
from app.regression import run_regression
from app.registry import UnknownPromptVersion, get_template, list_versions, sha
import regression_run
from app import config
from tests.stub_model import stub_predict as _stub_predict   # the tests' stand-in model

ROOT = Path(__file__).resolve().parent.parent

client = TestClient(app)


# ── 1. Smoke: UI + versioning contract ──────────────────────────────────────────

def test_health_reports_active_prompt():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["prompt_version"] == "classify@v3"
    assert len(body["prompt_sha"]) == 12          # content hash is stamped


def test_prompts_registry_lists_versions_and_one_active():
    r = client.get("/prompts")
    assert r.status_code == 200
    rows = r.json()
    tags = {row["tag"] for row in rows}
    assert {"classify@v1", "classify@v2", "classify@v3"} <= tags
    assert sum(1 for row in rows if row["active"]) == 1


def test_registry_refuses_an_unknown_version():
    # A tag that does not exist is refused - never quietly swapped for the active prompt.
    with pytest.raises(UnknownPromptVersion):
        get_template("classify@v999")
    # A "tag" that is really a path is refused too - even one that points at a real file
    # (requirements.txt), or at a real prompt under a second name the registry never lists.
    for path_like in ("../requirements", "../prompts/classify@v3", "classify@v3/../classify@v3"):
        with pytest.raises(UnknownPromptVersion):
            get_template(path_like)
    # ...while NO tag at all still means "the active version".
    assert get_template(None) == get_template("classify@v3")


# ── 2. Contract: the regression gate ────────────────────────────────────────────

_GOOD = [
    {"text": "I was charged twice", "expected_intent": "billing"},
    {"text": "the app crashes", "expected_intent": "technical"},
    {"text": "reset my password", "expected_intent": "account"},
]


def _perfect(text, template):
    if "charged" in text:
        return "billing"
    if "crashes" in text:
        return "technical"
    return "account"


def test_gate_passes_when_score_meets_threshold():
    report = run_regression("classify@v3", _perfect, cases=_GOOD, threshold=0.8)
    assert report.score == 1.0 and report.gate_passed is True


def test_gate_fails_below_threshold():
    bad = lambda text, template: "other"          # never correct on _GOOD
    report = run_regression("classify@v3", bad, cases=_GOOD, threshold=0.8)
    assert report.score == 0.0 and report.gate_passed is False
    # An empty set scored nothing, so it must fail - even at threshold 0.
    empty = run_regression("classify@v3", bad, cases=[], threshold=0.0)
    assert empty.total == 0 and empty.gate_passed is False


def test_golden_set_hash_pins_the_shipped_set():
    # Hashing the same list twice and asserting they match proves nothing - it would
    # pass against a hash function that returned a constant. Pin the REAL set instead:
    # this is the hash the reports publish, so an edit to data/golden_set.json has to
    # be a deliberate, reviewed diff. The same goes for the bar every report is judged against:
    # lowering the threshold turns a real regression green, so it is pinned here too.
    report = run_regression("classify@v3", _perfect)
    assert report.golden_set_hash == "d129cfceacdf"
    assert report.total == 12
    assert report.threshold == 0.8


def test_report_names_the_prompt_it_actually_ran():
    # The report names the prompt it scored, next to THAT prompt's SHA - and a tag that does
    # not exist is refused rather than scored as some other prompt.
    report = run_regression("classify@v2", _perfect, cases=_GOOD)
    assert report.prompt_version == "classify@v2"
    assert report.prompt_sha == sha("classify@v2")
    with pytest.raises(UnknownPromptVersion):
        run_regression("classify@v999", _perfect, cases=_GOOD)


# ── 3. Smoke: the classifier endpoint (llm monkeypatched) ───────────────────────

def test_classify_endpoint_stamps_version(monkeypatch):
    monkeypatch.setattr(llm, "classify", lambda text, template, model=None: "billing")
    r = client.post("/classify", json={"text": "I want a refund"})
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "billing"
    assert body["prompt_version"] == "classify@v3"
    assert len(body["prompt_sha"]) == 12
    # an override is served as asked, and a version that does not exist is a 404
    r = client.post("/classify", json={"text": "I want a refund", "version": "classify@v1"})
    assert r.json()["prompt_version"] == "classify@v1" == r.json()["requested_version"]
    r = client.post("/classify", json={"text": "I want a refund", "version": "classify@v999"})
    assert r.status_code == 404 and "unknown prompt version" in r.json()["detail"]
    r = client.post("/classify", json={"text": "I want a refund", "version": "../requirements"})
    assert r.status_code == 404                      # a path is not a version - no file is read
    # normalisation matches whole words: "another" is not "other", "nontechnical" not technical
    assert llm._normalise("Another billing problem") == "billing"
    assert llm._normalise("a nontechnical question") == "other"
    assert llm._normalise("technical issue") == "technical"      # v2's drifted label, recovered
    assert llm._normalise("billing_issue_double_charge") == "billing"


def test_classify_rejects_empty_text():
    r = client.post("/classify", json={"text": ""})
    assert r.status_code == 422
    assert client.post("/classify", json={"text": "   "}).status_code == 422   # blank is blank


def test_regression_check_takes_a_version_and_nothing_else(monkeypatch):
    # The gate's inputs are the frozen golden set, so the body is just the version.
    # A body of `{}` is legal and scores the active prompt. (No body at all is a 422 -
    # FastAPI rejects it before the route runs.)
    # Note it is `complete` that is stubbed, not `classify`: the gate scores the RAW
    # answer, so that is the seam the route actually calls.
    monkeypatch.setattr(llm, "complete", lambda text, template, model=None: "billing")
    r = client.post("/regression-check", json={})
    assert r.status_code == 200
    assert r.json()["prompt_version"] == "classify@v3"
    assert client.post("/regression-check").status_code == 422
    # A tag that does not exist is refused, never scored as the active prompt.
    r = client.post("/regression-check", json={"version": "classify@v999"})
    assert r.status_code == 404 and "unknown prompt version" in r.json()["detail"]
    assert client.post("/regression-check", json={"version": "../requirements"}).status_code == 404


# ── 4. Guards: the published numbers can never drift silently ───────────────────
# A prompt edit, a golden-set edit or a threshold change must be a deliberate, reviewed
# diff - never a surprise. These tests pin the exact prompt SHAs this package publishes,
# and how v1 and v2 each fail, so any change to them fails the build on purpose.

def test_prompt_shas_are_stable():
    # The exact SHAs this package publishes. Change a prompt file and this fails ON PURPOSE:
    # a prompt change is a deployment, so it must be a deliberate, reviewed diff.
    assert dict(list_versions()) == {
        "classify@v1": "5e1a36d65bd9",
        "classify@v2": "e6517c9de202",
        "classify@v3": "69993730133f",
    }


def test_v1_and_v2_fail_in_different_ways():
    # This is the lesson, pinned, on one technical case. Both prompts understand it; neither
    # answers with a word the contract accepts. v1 names no labels, so the model invents
    # its own; v2 names labels, but its wording for this one drifted from the contract.
    v1 = run_regression("classify@v1", _stub_predict).results[4]
    v2 = run_regression("classify@v2", _stub_predict).results[4]
    assert v1.expected == "technical"
    assert v1.predicted == "bug report"                                   # invented label
    assert v1.predicted not in llm._INTENTS                               # ...not one of the four
    assert v2.predicted == "technical issue"                              # the prompt's word
    assert v1.correct is False and v2.correct is False
    # ...while v2 still gets the cases whose wording matches the contract - which is
    # exactly why a partial score is the one that slips through review.
    assert run_regression("classify@v2", _stub_predict).results[0].correct is True


def test_cli_gate_refuses_an_unknown_tag():
    # Exit 2 - not 0 - so a typo in the workflow can never read as a green gate.
    run = subprocess.run([sys.executable, "regression_run.py", "classify@v999"],
                         cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 2
    assert "unknown prompt version" in run.stderr
    # ...and so is an ambiguous command line - two tags are never silently gated as one.
    assert regression_run.main(["classify@v3", "classify@v1"]) == 2


def test_cli_gate_exit_codes_are_the_gate(monkeypatch, capsys):
    # The CLI scores with llm.complete - the real model. In here the stand-in takes its
    # place, so every exit code is checked with no key and no network.
    monkeypatch.setattr(llm, "complete", lambda text, template, model=None: _stub_predict(text, template))
    assert regression_run.main(["classify@v3"]) == 0
    assert "GATE     : PASS" in capsys.readouterr().out
    assert regression_run.main(["classify@v1"]) == 1
    assert "GATE     : FAIL" in capsys.readouterr().out

    # 3 = could not score. A provider outage must never read as a regression (1) or a pass.
    def down(text, template, model=None):
        raise RuntimeError("connection refused")
    monkeypatch.setattr(llm, "complete", down)
    assert regression_run.main(["classify@v3"]) == 3
    assert "could not score" in capsys.readouterr().err

    # ...and neither may a missing key: the gate refuses rather than scoring with anything else.
    # An unset repository secret reaches the job as an EMPTY variable, which beats .env.
    monkeypatch.setenv("OPENAI_API_KEY", "")
    config.get_settings.cache_clear()
    assert regression_run.main(["classify@v3"]) == 3
    assert "no OPENAI_API_KEY" in capsys.readouterr().err


def test_settings_refuse_values_that_break_the_app():
    """A setting that would silently break the app stops it at startup instead. An
    ACTIVE_PROMPT_VERSION with no prompt file would otherwise boot a server whose /health 500s."""
    assert Settings(openai_api_key="k", active_prompt_version="classify@v1")    # a real version
    for bad in ("classify@v99", "../requirements"):
        with pytest.raises(ValidationError, match="unknown prompt version"):
            Settings(openai_api_key="k", active_prompt_version=bad)
    with pytest.raises(ValidationError, match="request_timeout_seconds"):
        Settings(openai_api_key="k", request_timeout_seconds=0)


def test_empty_completion_is_a_failure_not_an_intent(monkeypatch, capsys):
    """A model that returns nothing must fail the call - never come back as a confident
    "other" from /classify, or be scored by the gate as a wrong label."""
    class _Msg:
        content = None

    class _Choice:
        message, finish_reason = _Msg(), "length"

    class _Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    return type("Completion", (), {"choices": [_Choice()]})()
    monkeypatch.setattr(llm, "OpenAI", _Client)
    with pytest.raises(llm.ModelCallError, match="empty completion"):
        llm.complete("hi", "Message: {text}")
    r = client.post("/classify", json={"text": "I was charged twice."})
    assert r.status_code == 502 and "empty completion" in r.json()["detail"]
    assert regression_run.main(["classify@v3"]) == 3                 # could not score
    assert "could not score" in capsys.readouterr().err
