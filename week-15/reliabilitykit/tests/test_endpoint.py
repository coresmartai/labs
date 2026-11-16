"""Smoke + contract tests for ReliabilityKit.

No real API calls, no network, no GPU. The LLM-facing endpoints are exercised via the
pure functions (debugger, enforcement, upgrade) with stubs injected - that is where the
reliability logic actually lives.
"""
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import enforcement, llm
from app.config import Settings, get_settings
from app.enforcement import enforce, reset_breaker
from app.main import app
from app.prompts import UnknownPromptVersion, get_prompt, registry, resolve_tag, sha_for
from app.schemas import DiagnoseRequest, RootCause
from app.debugger import diagnose
from app.upgrade import load_frozen_set, run_ab

client = TestClient(app)


# ── 1. Smoke: the course-wide UI contract ───────────────────────────────────────

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    # health surfaces BOTH model ids, the active prompt version and that prompt's SHA
    assert "prompt_version" in body
    assert body["prompt_sha"] == sha_for(body["prompt_version"])
    assert set(body["models"]) == {"production", "candidate"}


def test_prompts_registry_marks_one_active():
    r = client.get("/prompts")
    assert r.status_code == 200
    rows = r.json()
    assert len(rows) >= 3                      # extract v1/v2/v3
    assert all(set(row) == {"tag", "sha", "active"} for row in rows)
    assert sum(1 for row in rows if row["active"]) == 1


# ── 2. Contract: the decision tree returns the right leaf for each root cause ────

def test_diagnose_parsing_failure_wins_first():
    # output never parsed -> parsing_failure regardless of other signals
    d = diagnose(DiagnoseRequest(
        output_parsed=False, retrieval_hits=5, top_score=0.9,
        claim_supported_by_context=True, instruction_is_specific=True,
        stronger_model_succeeds=False))
    assert d.root_cause == RootCause.PARSING_FAILURE
    assert d.layer == "Tool"


def test_diagnose_retrieval_gap_on_weak_retrieval():
    d = diagnose(DiagnoseRequest(
        output_parsed=True, retrieval_hits=0, top_score=0.1,
        claim_supported_by_context=False, instruction_is_specific=True,
        stronger_model_succeeds=False))
    assert d.root_cause == RootCause.RETRIEVAL_GAP
    assert d.layer == "Retrieval"


def test_diagnose_prompt_ambiguity():
    d = diagnose(DiagnoseRequest(
        output_parsed=True, retrieval_hits=5, top_score=0.8,
        claim_supported_by_context=True, instruction_is_specific=False,
        stronger_model_succeeds=False))
    assert d.root_cause == RootCause.PROMPT_AMBIGUITY
    assert d.layer == "Model"


def test_diagnose_model_mismatch_is_last_resort():
    d = diagnose(DiagnoseRequest(
        output_parsed=True, retrieval_hits=5, top_score=0.8,
        claim_supported_by_context=True, instruction_is_specific=True,
        stronger_model_succeeds=True))
    assert d.root_cause == RootCause.MODEL_MISMATCH
    assert d.layer == "Model"
    assert d.confidence == 0.6 and d.recommended_fix.startswith("Upgrade the model")
    # Unconfirmed (a stronger model did not get it right): same leaf, lower confidence, and
    # no upgrade advice - test first, and decompose if a stronger model fails too.
    u = diagnose(DiagnoseRequest(
        output_parsed=True, retrieval_hits=5, top_score=0.8,
        claim_supported_by_context=True, instruction_is_specific=True,
        stronger_model_succeeds=False))
    assert u.root_cause == RootCause.MODEL_MISMATCH and u.confidence == 0.5
    assert u.recommended_fix.startswith("Unconfirmed") and "decompose" in u.recommended_fix


def test_diagnose_endpoint_returns_schema():
    r = client.post("/diagnose", json={
        "output_parsed": False, "retrieval_hits": 3, "top_score": 0.7,
        "claim_supported_by_context": True, "instruction_is_specific": True,
        "stronger_model_succeeds": False})
    assert r.status_code == 200
    assert r.json()["root_cause"] == "parsing_failure"


# ── 3. Contract: the enforcement ladder ─────────────────────────────────────────

def test_enforce_strict_parse_succeeds():
    reset_breaker()
    good = '{"summary": "db full", "severity": "critical", "action_required": true}'
    res = enforce(good, correct=None)
    assert res.ok and res.rung == "strict_parse" and res.attempts == 1


def test_enforce_salvages_json_from_chatty_text():
    reset_breaker()
    chatty = 'Sure! {"summary": "x", "severity": "low", "action_required": false} hope that helps'
    res = enforce(chatty, correct=None)
    assert res.ok and res.data.severity == "low"


def test_enforce_climbs_to_correction_prompt():
    reset_breaker()
    fixed = '{"summary": "fixed", "severity": "high", "action_required": true}'
    told = []                                           # what the model is handed back
    res = enforce("not json at all", correct=lambda bad, err: told.append(err) or fixed)
    assert res.ok and res.rung == "correction_prompt" and res.attempts == 2
    # Rung 2 hands the model the REAL validation error, not a canned sentence.
    assert len(told) == 1 and told[0].startswith("output: Invalid JSON")
    told.clear()
    wrong_label = '{"summary": "x", "severity": "urgent", "action_required": true}'
    enforce(wrong_label, correct=lambda bad, err: told.append(err) or fixed)
    assert told[0].startswith("severity: String should match pattern")
    told.clear()                                        # ...not the stray {"z":1} before it
    enforce('{"z": 1} then ' + wrong_label, correct=lambda bad, err: told.append(err) or fixed)
    assert told[0].startswith("severity: String should match pattern")


def test_circuit_breaker_trips_after_threshold():
    reset_breaker()
    # 3 consecutive exhausted failures (threshold=3) -> 4th request short-circuits
    for _ in range(3):
        enforce("garbage", correct=lambda bad, err: "still garbage")
    res = enforce("garbage", correct=lambda bad, err: "still garbage")
    assert res.circuit_open is True and res.rung == "circuit_breaker"
    reset_breaker()


# ── 4. Contract: the model-upgrade gate uses a FROZEN set and a stable hash ──────

def test_upgrade_gate_promotes_equal_or_better():
    cases = [{"input": "a", "expected_severity": "high"},
             {"input": "b", "expected_severity": "low"}]
    predict = lambda text, model: "high" if text == "a" else "low"   # perfect on both
    report = run_ab("base", "cand", predict, cases=cases)
    assert report.verdict == "promote" and report.candidate.score == 1.0
    # ...but an EMPTY set is refused, never promoted: 0/0 vs 0/0 would otherwise read as "no worse".
    with pytest.raises(ValueError):
        run_ab("base", "cand", predict, cases=[])


def test_upgrade_gate_flags_rollback_risk_on_regression():
    cases = [{"input": f"c{i}", "expected_severity": "high"} for i in range(10)]
    def predict(text, model):
        if model == "cand" and text in ("c0", "c1", "c2"):
            return "low"          # candidate misses 3 -> 0.7 vs 1.0 baseline
        return "high"
    report = run_ab("base", "cand", predict, cases=cases)
    assert report.delta < 0 and report.verdict == "rollback-risk"


def test_frozen_set_hash_pins_the_shipped_ruler(tmp_path, monkeypatch):
    # Hashing the same list twice and asserting they match proves nothing - it would pass
    # against a hash function that returned a constant. Pin the REAL frozen set: this is
    # the hash stamped on every report and published in the README, so an edit to
    # data/frozen_test_set.json has to be a deliberate, reviewed diff.
    report = run_ab("base", "cand", lambda text, model: "high")
    assert report.frozen_set_hash == "cc4ef1b5a994"
    assert report.frozen_set_size == 10
    # A malformed ruler is refused on load: no label, not a list, or a label outside the four
    # levels (which would score both models 0 and read as "promote").
    for bad in ('[{"input": "x"}]', '{"input": "x", "expected_severity": "high"}',
                '[{"input": "x", "expected_severity": "urgent"}]'):
        (tmp_path / "bad.json").write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError, match="frozen set"):
            load_frozen_set(str(tmp_path / "bad.json"))
    # ...and over HTTP a broken or missing set is the server's 500, never a 502 that blames
    # the provider or a 404 that blames the caller.
    from app import upgrade
    for exc in (ValueError("frozen set unusable"), FileNotFoundError("frozen_test_set.json")):
        def refuse(exc=exc):
            raise exc
        monkeypatch.setattr(upgrade, "load_frozen_set", refuse)
        assert client.post("/upgrade-check", json={}).status_code == 500


def test_scoring_forgives_format_not_content():
    """A formatting wrapper around the right label is still that label - the gate must not read
    "High." as a regression. Anything wordier is not an answer, and is not guessed at."""
    answers = {"c0": "High.", "c1": "  **high**\n", "c2": "severity: high", "c3": "'high'",
               "c4": "Severity - High!", "c5": "high, maybe critical", "c6": "highly",
               "c7": "critical"}
    cases = [{"input": k, "expected_severity": "high"} for k in answers]
    report = run_ab("base", "cand", lambda text, model: answers[text], cases=cases)
    got = {r.input: (r.baseline_prediction, r.baseline_correct) for r in report.results}
    assert [got[k][1] for k in answers] == [True] * 5 + [False] * 3
    assert got["c5"][0] == "high, maybe critical"          # a hedge is kept as written - and wrong


# ── 5. The "hold" band - the third verdict, exercised ───────────────────────────
# `upgrade.py` has three verdicts, and each needs its own test to prove it fires. The band you
# never test is the band you do not have. Note it takes a HUNDRED-case set to reach: with the
# ten shipped cases the smallest non-zero delta is 0.1, five times the tolerance, so `hold` is
# literally unreachable on the frozen set - which the README spells out.
# This test therefore builds its own synthetic set and does not touch data/frozen_test_set.json.

def test_upgrade_gate_holds_within_tolerance(monkeypatch, capsys):
    cases = [{"input": f"case-{i}", "expected_severity": "high"} for i in range(100)]

    def predict(text, model):
        # candidate misses exactly one case out of a hundred -> 0.99 vs 1.0 -> delta -0.01,
        # inside the 0.02 tolerance. Not clearly worse. A human makes the call.
        if model == "cand" and text == "case-0":
            return "low"
        return "high"

    report = run_ab("base", "cand", predict, cases=cases)
    assert report.baseline.score == 1.0
    assert report.candidate.score == 0.99
    assert report.delta == -0.01
    assert -report.tolerance <= report.delta < 0        # inside the band, and below baseline
    assert report.verdict == "hold"

    # ...and the CLI gate does NOT block on it: eval_run.py itself exits 0 on hold.
    import eval_run
    from app import upgrade
    s = get_settings()
    monkeypatch.setattr(upgrade, "load_frozen_set", lambda: cases)
    monkeypatch.setattr(upgrade, "live_predict", lambda text, model: predict(
        text, "cand" if model == s.candidate_model else "base"))
    assert eval_run.main() == 0
    assert "VERDICT  : hold" in capsys.readouterr().out


def test_hold_is_unreachable_on_the_ten_case_frozen_set():
    # The README's note on the hold band, pinned as a test: on 10 cases the smallest non-zero
    # delta is 0.1 - five times the tolerance - so a real hold can never fire here. Production
    # sets run hundreds of cases. This is why the test above needs its own 100-case set.
    cases = load_frozen_set()
    assert len(cases) == 10
    smallest_nonzero_delta = round(1 / len(cases), 3)
    assert smallest_nonzero_delta > get_settings().upgrade_regression_tolerance


# ── 6. The report is evidence: it names the models and carries the rollback trigger

def test_upgrade_report_carries_rollback_trigger():
    cases = [{"input": "a", "expected_severity": "high"}]
    report = run_ab("base", "cand", lambda text, model: "high", cases=cases)
    assert report.rollback_trigger == get_settings().rollback_trigger
    assert report.rollback_trigger.strip()          # never empty - it is a guardrail or it isn't


def test_eval_run_reports_the_real_model_ids(monkeypatch, capsys):
    # A report that prints the words "baseline" and "candidate" cannot be pasted into the
    # decision log: it never says WHAT it scored. So eval_run must print the real model ids.
    # eval_run scores with upgrade.live_predict - the real models. In here the stand-in from
    # tests/stub_model.py takes its place, so every exit code is checked with no key, no network.
    import eval_run
    from app import upgrade
    from tests.stub_model import make_predict

    s = get_settings()
    monkeypatch.setattr(upgrade, "live_predict", make_predict(s.candidate_model))
    exit_code = eval_run.main()
    out = capsys.readouterr().out
    assert s.openai_model in out and s.candidate_model in out
    assert "baseline : baseline" not in out and "candidate: candidate" not in out
    # the fixture's one-row regression is caught, named, and blocks the promote
    assert "cc4ef1b5a994" in out and "10/10 = 1.0" in out and "9/10 = 0.9" in out
    assert "rollback-risk" in out and exit_code == 1

    # 3 = could not score. An outage or an unresolvable alias is not a verdict on the candidate.
    def down(text, model):
        raise RuntimeError("model not found")
    monkeypatch.setattr(upgrade, "live_predict", down)
    assert eval_run.main() == 3
    assert "could not score" in capsys.readouterr().err

    # ...and neither is a missing key: the gate refuses rather than scoring with anything else.
    # (conftest keeps .env out of the suite, so the key really is gone.)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    get_settings.cache_clear()
    assert eval_run.main() == 3
    assert "no OPENAI_API_KEY" in capsys.readouterr().err
    # An unset repository secret reaches the job as an EMPTY variable - still a missing key.
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()
    assert eval_run.main() == 3
    assert "no OPENAI_API_KEY" in capsys.readouterr().err

    # ...and a bad setting is reported as itself, not blamed on the key.
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("FALLBACK_MAX_ATTEMPTS", "abc")
    get_settings.cache_clear()
    assert eval_run.main() == 3
    err = capsys.readouterr().err
    assert "invalid settings: fallback_max_attempts" in err and "OPENAI_API_KEY" not in err


def test_no_candidate_refuses_the_gate_but_the_app_still_runs(monkeypatch, capsys):
    """An unset CANDIDATE_MODEL must never be filled in with the production model - the gate would
    score production against itself and say "promote". The app still starts and serves the rest,
    the gate refuses before any model call, and no call ever defaults an empty model id."""
    import eval_run
    from app import main, upgrade

    def never(text, model):
        raise AssertionError("the gate called a model with no candidate set")
    monkeypatch.setattr(main, "live_predict", never)
    monkeypatch.setattr(upgrade, "live_predict", never)
    monkeypatch.setenv("CANDIDATE_MODEL", "")
    get_settings.cache_clear()

    assert client.get("/health").status_code == 200                 # the app runs...
    assert client.get("/prompts").status_code == 200
    r = client.post("/upgrade-check", json={})                       # ...the gate refuses
    assert r.status_code == 400 and "CANDIDATE_MODEL" in r.json()["detail"]
    assert eval_run.main() == 3
    assert "no candidate model" in capsys.readouterr().err
    with pytest.raises(llm.ModelCallError, match="no model id"):
        llm.complete("x", model="")

    # A candidate named in the request still works: only a MISSING one is refused.
    monkeypatch.setattr(main, "live_predict", lambda text, model: "high")
    r = client.post("/upgrade-check", json={"candidate_model": "cand-x"})
    assert r.status_code == 200 and r.json()["candidate"]["model"] == "cand-x"


def test_prompt_shas_are_stable():
    # Change a prompt template and this fails on purpose: a prompt change is a deployment.
    assert {row["tag"]: row["sha"] for row in registry()} == {
        "extract@v1": "763a071b330a",
        "extract@v2": "82c5816cce39",
        "extract@v3": "730d86aa1f29",
    }


# ── 7. The guards: failures that are easy to reintroduce ────────────────────────
# Each of these pins one: a 500 where the contract says 502, a breaker that cannot see
# the likeliest failure, a salvage that spans the whole string, a rollback target that
# drops the incident text, and a correction prompt that never shows the model the
# incident at all.

def test_correction_rung_failure_is_502_not_500(monkeypatch):
    """A provider error during the CORRECTION call must surface as 502, like any other
    model-call failure. Left unhandled in `enforce()`, it would escape as a 500."""
    def boom(prompt, model=None):
        raise llm.ModelCallError("AuthenticationError: invalid api key")
    monkeypatch.setattr(llm, "complete", boom)
    # force_fallback injects unparseable text, so the ladder reaches the correction rung
    r = client.post("/generate", json={"text": "disk full", "force_fallback": True})
    assert r.status_code == 502
    assert "model call failed" in r.json()["detail"]


def test_correction_rung_failure_counts_toward_the_breaker():
    """A provider outage that only ever hits the correction rung must still trip rung 3,
    or the breaker silently protects nothing."""
    def boom(bad, error):
        raise llm.ModelCallError("provider down")

    before = enforcement._breaker.consecutive_failures
    for _ in range(get_settings().circuit_breaker_threshold):
        with pytest.raises(llm.ModelCallError):
            enforce("not json", correct=boom)
    assert enforcement._breaker.consecutive_failures == before + get_settings().circuit_breaker_threshold
    assert enforcement.breaker_is_open() is True


def test_correction_prompt_carries_the_incident_text(monkeypatch):
    """Rung 2 must see what it is extracting FROM. Handed only its bad output and the error,
    a model "corrects" the bad line into a valid object about nothing - and it passes."""
    prompts = []

    def answer(prompt, model=None):
        prompts.append(prompt)
        return '{"summary":"Disk full on db-1.","severity":"critical","action_required":true}'
    monkeypatch.setattr(llm, "complete", answer)
    r = client.post("/generate", json={"text": "Disk full on db-1; writes are failing.",
                                        "force_fallback": True})
    assert r.status_code == 200 and r.json()["rung"] == "correction_prompt"
    assert len(prompts) == 1                            # force_fallback skips the first call
    assert "Disk full on db-1; writes are failing." in prompts[0]


@pytest.mark.parametrize("raw, expect_ok", [
    ('{"summary":"a","severity":"low","action_required":false}', True),          # strict
    ('Sure! {"summary":"a","severity":"low","action_required":false} ok?', True),  # chatty
    ('```json\n{"summary":"a","severity":"low","action_required":false}\n```', True),
    ('{"summary":"a","severity":"low","action_required":false} and {"z":1}', True),  # trailing
    ('{"summary":"a","severity":"low","action_required":false,"meta":{"k":1}}', True),  # nested
    ('{"summary":"use } carefully","severity":"low","action_required":false}', True),
    ('The incident looks pretty bad to me.', False),
    ('{"summary": "cut off mid-obj', False),
    # a stray brace in the prose BEFORE the JSON must not hide the object that follows it
    ('Use { carefully. {"summary":"a","severity":"low","action_required":false}', True),
    ('Template {x} then {"summary":"a","severity":"low","action_required":false}', True),
    ('{"z":1} then {"summary":"a","severity":"low","action_required":false}', True),  # 1st invalid
])
def test_salvage_handles_the_shapes_a_model_actually_returns(raw, expect_ok):
    r"""A greedy `\{.*\}` regex runs to the LAST brace in the string, so a trailing object
    breaks salvage and a nested one works only by luck. Hence a balanced scan, not a regex -
    and every `{` is tried in turn, so a stray brace before the JSON does not hide it."""
    result = enforce(raw)
    assert result.ok is expect_ok


def test_every_prompt_version_renders_the_incident_text():
    """Rollback targets must still WORK. A version whose template omits `{text}` would make
    `PROMPT_VERSION=extract@v1` ship a prompt with no incident in it."""
    for row in registry():
        tag = row["tag"]
        rendered = get_prompt(tag, text="DISK FULL on billing-api")
        assert "DISK FULL on billing-api" in rendered, f"{tag} dropped the incident text"


def test_unknown_prompt_version_is_refused_not_swapped():
    """An unknown tag is refused - never quietly swapped for another version. Serving a
    different prompt and stamping that prompt's SHA on the result is still the wrong prompt."""
    assert resolve_tag("extract@v1") == "extract@v1"
    for call in (resolve_tag, sha_for, lambda tag: get_prompt(tag, text="x")):
        with pytest.raises(UnknownPromptVersion):
            call("extract@v99")
    # ...and a misconfigured PROMPT_VERSION stops the process at startup, like a missing key.
    with pytest.raises(ValidationError, match="unknown prompt version: extract@v99"):
        Settings(openai_api_key="k", prompt_version="extract@v99")


def test_generate_rejects_blank_text(monkeypatch):
    """Whitespace is not an incident: "   " is a 422 like "", before any model call."""
    def never(prompt, model=None):
        raise AssertionError("a blank incident reached the model")
    monkeypatch.setattr(llm, "complete", never)
    for text in ("", "   ", "\n\t "):
        assert client.post("/generate", json={"text": text}).status_code == 422


@pytest.mark.parametrize("field, value", [
    ("circuit_breaker_threshold", 0),          # open before the first request
    ("fallback_max_attempts", -1),
    ("upgrade_regression_tolerance", -0.1),
    ("request_timeout_seconds", 0),
])
def test_settings_refuse_values_that_break_the_app(field, value):
    """A setting that would silently break the app stops it at startup instead."""
    with pytest.raises(ValidationError, match=field):
        Settings(openai_api_key="k", **{field: value})


def _junk(prompt, model=None):
    return "still not valid json"                      # a model whose every answer is unparseable


def test_generate_breaker_http_contract(monkeypatch):
    """What the HTTP caller sees as the breaker fills, and what every 200 is stamped with.

    The requests that run out of rungs return their own result (200, ok=false, exhausted) -
    including the one that trips the breaker. Only the NEXT request is refused, with a 503,
    before any model call is made."""
    calls = []

    def counting_junk(prompt, model=None):
        calls.append(1)
        return _junk(prompt)
    monkeypatch.setattr(llm, "complete", counting_junk)
    s = get_settings()
    for i in range(1, s.circuit_breaker_threshold + 1):
        r = client.post("/generate", json={"text": "disk full", "force_fallback": True})
        body = r.json()
        assert r.status_code == 200 and body["ok"] is False and body["rung"] == "exhausted"
        assert body["circuit_open"] is (i == s.circuit_breaker_threshold)
        # the result names the prompt it rendered, next to THAT prompt's SHA
        assert body["prompt_version"] == s.prompt_version
        assert body["prompt_sha"] == sha_for(s.prompt_version)
    before = len(calls)
    r = client.post("/generate", json={"text": "disk full", "force_fallback": True})
    assert r.status_code == 503 and r.json()["detail"].startswith("Circuit open")
    assert len(calls) == before                          # refused without calling the model


def test_generation_call_outage_trips_the_breaker(monkeypatch):
    """A provider outage hits the FIRST model call, before the ladder. It must count toward
    the breaker too, or rung 3 never sees the failure most likely to happen."""
    calls = []

    def down(prompt, model=None):
        calls.append(1)
        raise llm.ModelCallError("APIConnectionError: Connection error.")
    monkeypatch.setattr(llm, "complete", down)
    for _ in range(get_settings().circuit_breaker_threshold):
        r = client.post("/generate", json={"text": "disk full"})
        assert r.status_code == 502 and "model call failed" in r.json()["detail"]
    assert enforcement.breaker_is_open() is True
    before = len(calls)
    assert client.post("/generate", json={"text": "disk full"}).status_code == 503
    assert len(calls) == before                          # the open circuit spares the provider


def test_empty_completion_is_a_failure_not_an_answer(monkeypatch):
    """A model that returns nothing - e.g. a reasoning model that spent its whole token budget -
    must fail the call, not be scored as a wrong label and read as a regression."""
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
        llm.complete("classify this")
