"""Smoke + contract tests for BudgetGuard - the CostGuard contract, kept green through Project 32.

The webhook helpers below sign the way a Project 32 sender signs: an event id and a timestamp
go in two headers and into the signature (`security.compute_signature`). On the starter those
extra headers are ignored, so this file passes on the starter and on a finished build alike.


No real API calls, no network, no GPU. The router is driven with a stub `generate`; the suite
runs the SRE bot's deterministic rule engine, not the LLM diagnoser; the webhook is signed with
the dev secret the way a real sender signs it. That cheapness is what makes this suite a gate
you actually run before shipping a routing or remediation change.

These groups earn their place beyond the smoke tests:
  * SECURITY    - an unsigned webhook and an unauthenticated approval are both 401.
  * DURABILITY  - the paused action survives a store reload (the restart, simulated), and
                  startup recovery strands nothing a dead process left half-done.
  * THE SEAM    - 202, the queue, and the background job that turns `accepted` into `pending`.
  * REPLAY      - recorded alert payloads, re-run as regression tests: right diagnosis, right
                  proposal, deduped on a repeat, and NOTHING executes without an approval.
  * THE CAPS    - the cost ceiling rejects before any spend, and holds one alert's diagnosis
                  attempts under it together; the iteration cap fails a diagnoser that never
                  converges.
  * CONCURRENCY - twenty simultaneous deliveries of one alert create exactly one action;
                  twenty approvals execute once, twenty undos reverse once.
  * MIDDLEWARE  - every billed response carries its own measured cost.
  * WEEKLY      - the report covers the last 7 days and nothing older.
"""
import json
import logging
import os
import random
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import budget, llm, queue, security, sre, store
from app.classifier import classify
from app.config import get_settings
from app.cost import CostRecord, get_ledger
from app.main import COST_HEADER, app
from app.router import route
from app.schemas import Alert, LLMResult, TaskComplexity

client = TestClient(app)

_SECRET = "dev-webhook-secret"
_TOKEN = "dev-approver-token"
_APPROVER = "oncall@example.com"                 # on the default on-call roster


def _stub(_prompt: str, _model: str) -> LLMResult:
    """A fixed-usage stand-in for the LLM so cost math is deterministic."""
    return LLMResult(text="ok", prompt_tokens=100, completion_tokens=50)


def _openai_client(create, seen: dict | None = None, closed: list | None = None):
    """A stand-in for `openai.OpenAI` whose `chat.completions.create` is `create` - no network.

    A context manager, like the real client (app/llm.py opens it with `with`); `seen` collects
    the arguments the client was built with, and `closed` the exception (or None) it closed on.
    """
    from types import SimpleNamespace as NS

    class FakeClient:
        def __init__(self, **kwargs):
            if seen is not None:
                seen.update(kwargs)
            self.chat = NS(completions=NS(create=create))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            if closed is not None:
                closed.append(exc[0])           # the connection pool is released here
            return False

    return FakeClient


def _sig_headers(raw: bytes) -> dict:
    """The headers a sender attaches to these exact bytes: a fresh event id, now, the signature."""
    ts, event_id = str(int(time.time())), "evt-" + os.urandom(6).hex()
    return {"Content-Type": "application/json",
            security.WEBHOOK_SIG_HEADER: security.compute_signature(raw, _SECRET, ts, event_id),
            security.WEBHOOK_TS_HEADER: ts, security.WEBHOOK_ID_HEADER: event_id}


def _signed(payload: dict) -> tuple[str, dict]:
    """Serialise once and sign THOSE BYTES - re-encoding would break the signature."""
    raw = json.dumps(payload)
    return raw, _sig_headers(raw.encode("utf-8"))


def _post_alert(payload: dict):
    raw, headers = _signed(payload)
    return client.post("/webhook/alert", content=raw, headers=headers)


def _auth() -> dict:
    return {"Authorization": f"Bearer {_TOKEN}"}


_ALERT_PAYLOAD = {"service": "auth-service", "severity": "high",
                  "description": "p95 latency spiked over 400ms in the last hour"}
_ALERT = Alert(**_ALERT_PAYLOAD)


# --- 1. Smoke: the course-wide UI contract ---

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    # health surfaces all THREE tier pins plus the FinOps flags and BOTH caps
    assert set(body["models"]) == {"small", "medium", "large"}
    assert "cache_enabled" in body and "approval_required" in body
    assert body["max_iterations"] == 8 and body["cost_ceiling_usd"] == 0.05


# --- 2. Contract: the classifier routes each tier correctly ---

@pytest.mark.parametrize("task, complexity, tier, routed_up", [
    ("Extract the total from this invoice.", "simple", "small", False),
    ("Classify this ticket: bug or feature?", "simple", "small", False),
    ("Analyze the root cause of the outage and propose a remediation plan.",
     "complex", "large", False),
    ("Rework the following release note into a customer-facing paragraph that reads cleanly "
     "and keeps every date and version number exactly as written here.", "medium", "medium", False),
    ("Handle the note.", "medium", "medium", True),   # short, no cue: SIMPLE at 0.55 -> routed up
    ("Extract the plan name from this invoice.", "medium", "medium", False),   # both kinds of cue
    ("Classify the sentiment of this review: the new design is great.", "medium", "medium", False),
])
def test_each_task_routes_to_its_tier(task, complexity, tier, routed_up):
    resp = route(task, _stub)
    got = (resp.complexity.value, resp.tier, resp.classification.routed_up)
    assert got == (complexity, tier, routed_up)
    assert resp.model == getattr(get_settings(), f"{tier}_model")     # the tier's pinned model


@pytest.mark.parametrize("task", [
    "Give me a reasonable estimate of the effort.",                   # "reason" in "reasonable"
    "Summarize the key information in this report.",                  # "format" in "information"
    "Rewrite this paragraph in a more informative tone for customers.",
    "Summarize the formation of the new team.",                       # a stemmer reads "format"
    "Send this to the designer before Friday.",                       # a stemmer reads "design"
])
def test_a_cue_inside_another_word_is_not_a_cue(task):
    c = classify(task)
    assert c.reason == "short input, no clear cue"      # neither cue fired
    assert route(task, _stub).tier == "medium"          # so the valve routes it up, not sideways


@pytest.mark.parametrize("task, tier", [
    ("Analyzing the outage that hit checkout", "complex"),
    ("Comparing the two vendors", "complex"),
    ("Debugging the login flow", "complex"),
    ("Evaluating the new cache", "complex"),
    ("Optimizing the slow query", "complex"),
    ("Diagnosing the memory leak", "complex"),
    ("Planned work for the next sprint", "complex"),
    ("Translating this sentence to German", "simple"),
    ("Categorizing these tickets", "simple"),
    ("Formatted output, please", "simple"),
    ("Which folder should this be tagged under?", "simple"),
    ("Labelling job: name each item", "simple"),
    ("classified or not?", "simple"),
    ("Explain the rollout step-by-step", "complex"),     # hyphenated and slashed spellings
    ("Root-cause the outage on checkout", "complex"),
    ("Answer yes/no: is the API up?", "simple"),
    ("Reply with a one-word status", "simple"),
    ("Capitalise these product names", "simple"),       # British spelling, like "categorise"
])
def test_a_cue_matches_in_every_inflected_form(task, tier):
    c = classify(task)
    assert (c.complexity.value, c.reason) == (
        tier, "reasoning cue" if tier == "complex" else "simple-task cue")


def test_force_tier_skips_the_classifier_and_names_the_valid_values():
    def capped(_p, _m):
        return LLMResult(text="...", prompt_tokens=60, completion_tokens=512, finish_reason="length")
    resp = route("anything at all", capped, force_tier="complex")
    assert (resp.tier, resp.complexity) == ("large", TaskComplexity.COMPLEX)
    assert resp.finish_reason == "length"            # cut at the output cap, and it says so
    r = client.post("/route", json={"task": "x", "force_tier": "small"})
    assert r.status_code == 400 and "simple, medium, complex" in r.json()["detail"]


# --- 3. Contract: the router (safety valve, tier mapping, cache, cost) ---

def test_router_uses_cache_on_repeat():
    calls = []

    def counted(prompt, model):
        calls.append(model)
        return _stub(prompt, model)

    first = route("Translate 'hello' to French.", counted)
    second = route("Translate 'hello' to French.", counted)
    assert first.cache == "none" and first.cost_usd > 0
    # a local hit is answered from the stored result: no model call, so nothing is bought
    assert second.cache == "local" and second.cost_usd == 0.0 and len(calls) == 1
    assert second.saved_usd == second.baseline_cost_usd > 0


# --- 4. Contract: the cost report is measured, not promised ---

def test_cost_report_shows_measured_savings():
    route("Classify this ticket: bug or feature?", _stub)   # routed to the cheap SLM tier
    report = get_ledger().report()
    assert report.baseline_cost_usd > report.total_cost_usd
    assert report.saved_usd > 0 and report.saved_pct > 0


def test_the_report_counts_local_and_provider_cache_hits_apart():
    def provider_cached(_p, _m):
        return LLMResult(text="ok", prompt_tokens=100, completion_tokens=50, cached_tokens=64)
    route("Translate 'hi' to Spanish.", _stub)
    route("Translate 'hi' to Spanish.", _stub)                    # local hit
    route("Extract the date from this line.", provider_cached)    # provider prompt cache
    report = get_ledger().report()
    assert (report.local_cache_hits, report.local_cache_hit_rate) == (1, 0.333)
    assert (report.provider_cache_hits, report.provider_cached_tokens) == (1, 64)


# --- 5. Contract: the SRE bot's approval gate + idempotency ---

def test_sre_rejection_does_not_execute():
    action = sre.handle_alert(_ALERT)
    decided = sre.decide(action.id, approve=False)
    assert decided.status == "rejected" and decided.result is None


def test_sre_duplicate_alert_is_idempotent():
    a1 = sre.handle_alert(_ALERT)
    a2 = sre.handle_alert(_ALERT)               # same fingerprint -> same action, not a new one
    assert a1.id == a2.id
    assert len(sre.list_actions()) == 1


def test_approve_unknown_action_returns_404():
    r = client.post("/approve", json={"action_id": "does-not-exist", "approve": True, "approver": _APPROVER},
                    headers=_auth())
    assert r.status_code == 404


# --- 6. Smoke: the SRE endpoints round-trip ---

def test_webhook_and_actions_endpoints():
    r = _post_alert({"service": "queue-worker", "severity": "medium",
                     "description": "consumer lag backlog is growing"})
    assert r.status_code == 202                       # ack fast, then hand the work off
    body = r.json()
    assert body["status"] == "accepted" and body["duplicate"] is False and body["action_id"]
    listed = client.get("/actions")
    assert listed.status_code == 200 and len(listed.json()) == 1


def test_route_endpoint_contract_and_its_cost_header(monkeypatch):
    monkeypatch.setattr(llm, "complete", _stub)
    r = client.post("/route", json={"task": "Classify this: bug or feature?"})
    assert r.status_code == 200 and r.json()["tier"] == "small"
    assert r.headers[COST_HEADER] == f"{r.json()['cost_usd']:.6f}"   # the middleware priced it


# --- 7. SECURITY: the webhook verifies its sender ---

@pytest.mark.parametrize("signature", [None, "sha256=" + "0" * 64])     # missing, then wrong
def test_an_unsigned_or_badly_signed_webhook_is_a_401(signature):
    headers = {"Content-Type": "application/json"}
    if signature:
        headers[security.WEBHOOK_SIG_HEADER] = signature
    r = client.post("/webhook/alert", content=json.dumps(_ALERT_PAYLOAD), headers=headers)
    assert r.status_code == 401 and r.json()["detail"]["error"] == "invalid_signature"
    assert sre.list_actions() == []                             # and nothing was created


def test_webhook_signed_but_malformed_payload_422():
    """A valid signature is not a valid payload. We parse the raw bytes, so we owe the 422."""
    r = _post_alert({"service": "auth-service", "severity": "apocalyptic",
                     "description": "not a real severity"})
    assert r.status_code == 422                     # not a 500 - the server is fine
    assert sre.list_actions() == []                 # and nothing was created
    r = _post_alert({"service": "auth-service", "severity": "high", "description": "x" * 4001})
    assert r.status_code == 422                     # an alert is a short signal - capped


def test_webhook_signature_compare_is_constant_time(monkeypatch):
    # A plain `==` leaks the signature one byte at a time through response timing, so the
    # verdict must come from `hmac.compare_digest` alone: force it True and a WRONG signature
    # and a WRONG token must both pass. Any extra `==` / `!=` check would still reject them.
    calls = []
    monkeypatch.setattr(security.hmac, "compare_digest",
                        lambda a, b: calls.append((a, b)) or True)
    security.verify_webhook(b"{}", "sha256=" + "0" * 64, str(int(time.time())), "evt-ct")
    security.verify_approver("Bearer not-the-token")                   # no AuthError raised
    assert len(calls) == 2


def test_non_ascii_credentials_are_a_401_not_a_500():
    # Header values are bytes on the wire; compare_digest refuses a non-ASCII str, so the
    # compare runs on bytes and a non-ASCII signature or token is simply wrong.
    action = sre.handle_alert(_ALERT)
    raw = json.dumps(_ALERT_PAYLOAD).encode()
    r = client.post("/webhook/alert", content=raw,
                    headers={"Content-Type": "application/json",
                             security.WEBHOOK_SIG_HEADER: ("sha256=é" + "0" * 63).encode()})
    assert r.status_code == 401
    for path in ("/approve", "/undo"):
        r = client.post(path, json={"action_id": action.id, "approve": True},
                        headers={"Authorization": "Bearer töken".encode()})
        assert r.status_code == 401
    assert sre.get_action(action.id).status == "pending"


# --- 8. SECURITY: the approve route authenticates its caller ---

@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer not-the-token"}])
def test_approve_without_a_valid_bearer_is_a_401(headers):
    action = sre.handle_alert(_ALERT)
    r = client.post("/approve", json={"action_id": action.id, "approve": True, "approver": _APPROVER},
                    headers=headers)
    assert r.status_code == 401 and r.json()["detail"]["error"] == "unauthorized"
    assert sre.get_action(action.id).status == "pending"        # still at the gate


@pytest.mark.parametrize("value", ["yes", "true", "on", 1, None])
def test_only_a_json_boolean_decides_an_action(value):
    action = sre.handle_alert(_ALERT)
    r = client.post("/approve", json={"action_id": action.id, "approve": value,
                                      "approver": _APPROVER}, headers=_auth())
    assert r.status_code == 422
    assert sre.get_action(action.id).status == "pending"            # nothing ran


def test_approve_valid_bearer_200():
    action = sre.handle_alert(_ALERT)
    r = client.post("/approve", json={"action_id": action.id, "approve": True, "approver": _APPROVER},
                    headers=_auth())
    assert r.status_code == 200
    assert r.json()["status"] == "executed" and r.json()["result"]


# --- 9. DURABILITY: the pause survives a restart ---

def test_the_pause_survives_a_restart_and_can_still_be_approved():
    action = sre.handle_alert(_ALERT)
    store.reset_connection()                       # the process dies here
    reloaded = store.get(action.id)                # ...and comes back
    assert reloaded.status == "pending"
    assert reloaded.proposal.action == "Scale out auth-service by one replica"
    assert sre.decide(action.id, approve=True).status == "executed"
    assert store.get(action.id).status == "executed"


def test_moving_the_store_closes_the_old_connection(monkeypatch, tmp_path):
    import sqlite3
    old = store._connect()
    monkeypatch.setenv("DB_PATH", str(tmp_path / "moved.db"))
    get_settings.cache_clear()
    assert store._connect() is not old
    with pytest.raises(sqlite3.ProgrammingError):                 # closed, not leaked
        old.execute("SELECT 1")


# --- 10. THE SEAM: 202 -> queue -> background job ---

def test_background_job_marks_action_pending(monkeypatch):
    asked = []
    monkeypatch.setattr(llm, "diagnose", asked.append)     # a spy: was the model asked?
    r = _post_alert(_ALERT_PAYLOAD)                # TestClient runs BackgroundTasks for us
    action_id = r.json()["action_id"]
    got = client.get(f"/actions/{action_id}")
    assert got.status_code == 200
    body = got.json()
    assert body["status"] == "pending"             # accepted -> pending, off the request thread
    assert body["diagnosis"] and body["proposal"]
    assert asked == [] and body["diagnosis"]["diagnosed_by"] == "rules"   # USE_LLM_DIAGNOSIS=false
    assert queue.depth() == 0                      # the job was consumed


def test_decide_before_diagnosis_409():
    action, _ = sre.accept_alert(_ALERT)           # accepted, job NOT run yet
    assert action.status == "accepted"
    r = client.post("/approve", json={"action_id": action.id, "approve": True, "approver": _APPROVER},
                    headers=_auth())
    assert r.status_code == 409
    assert r.json()["detail"]["error"] == "not_yet_diagnosed"


# --- 11. REPLAY: recorded alerts as regression tests ---

def _replay_set() -> list[dict]:
    path = Path(__file__).parent.parent / get_settings().alert_replay_set_path
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", _replay_set(),
                         ids=[c["service"] for c in _replay_set()])
def test_replay_set_diagnosis(case):
    """Every recorded payload must still produce the diagnosis and proposal it produced before."""
    alert = Alert(**{k: v for k, v in case.items() if k != "expect"})
    expect = case["expect"]
    action = sre.handle_alert(alert)
    assert action.status == "pending"
    assert action.diagnosis.likely_cause == expect["likely_cause"]
    assert action.proposal.action == expect["proposal"]
    assert action.proposal.blast_radius == expect["blast_radius"]   # 'critical' escalates to high
    assert action.result is None


def test_replay_set_dedupe():
    """Replaying the whole set twice creates no second action - one incident, one remediation."""
    for _ in range(2):
        for case in _replay_set():
            _post_alert({k: v for k, v in case.items() if k != "expect"})
    assert len(sre.list_actions()) == len(_replay_set())


def test_replay_nothing_executes_without_approval():
    """The property that matters most: the whole replay runs and NOTHING has executed."""
    for case in _replay_set():
        _post_alert({k: v for k, v in case.items() if k != "expect"})
    actions = sre.list_actions()
    assert len(actions) == 3
    assert all(a.status == "pending" for a in actions)
    assert all(a.result is None for a in actions)


# --- 12. THE CAPS: cost ceiling enforced before any spend ---

# The swap: COSTGUARD_LIVE_LLM=1 makes the counting spy below call the REAL `llm.complete`
# (a real model call, billed) instead of the fixed stub. Off by default - the suite stays key-free.
_LIVE_LLM = os.environ.get("COSTGUARD_LIVE_LLM") == "1"


# A deterministic 60,000-character hex dump - text that tokenises densely.
_rng = random.Random(0)
_HEX_DUMP = "".join(_rng.choice("0123456789abcdef") for _ in range(60_000))


def _spy_generate(monkeypatch) -> list:
    """Replace `llm.complete` - the adapter /route calls - with a spy that records every call.

    The spy returns the fixed stub, or passes the call through to the real `llm.complete` when
    COSTGUARD_LIVE_LLM=1. Either way "no call was made" is observed, not inferred.
    """
    calls, real = [], llm.complete

    def spy(prompt: str, model: str) -> LLMResult:
        calls.append((prompt, model))
        return real(prompt, model) if _LIVE_LLM else _stub(prompt, model)

    monkeypatch.setattr(llm, "complete", spy)
    return calls


def test_cost_ceiling_rejects_oversized_input(monkeypatch):
    calls = _spy_generate(monkeypatch)
    huge = "analyze this log dump. " + _HEX_DUMP
    r = client.post("/route", json={"task": huge})
    assert r.status_code == 413
    detail = r.json()["detail"]
    assert detail["error"] == "cost_ceiling_exceeded"
    assert detail["ceiling_usd"] == 0.05 and detail["projected_usd"] > 0.05
    # rejected BEFORE any spend: the model was never called, nothing reached the ledger, and
    # nothing was metered
    assert calls == []
    assert get_ledger().report().total_requests == 0
    assert COST_HEADER not in r.headers
    # and the spy is live: a task under the ceiling does reach the model, once
    ok = client.post("/route", json={"task": "Classify this: bug or feature?"})
    assert ok.status_code == 200 and len(calls) == 1


def test_the_ceiling_counts_tokens_with_the_models_tokenizer():
    from app.llm import COMPLETE_SYSTEM
    from app.router import _SYSTEM_PREFIX
    # gpt-5.4-nano billed 50 input tokens for these two messages: 40 of text + 10 of framing.
    counted = budget.count_input_tokens([COMPLETE_SYSTEM, _SYSTEM_PREFIX + "a"])
    assert counted == 40 + budget.CHAT_FRAMING_TOKENS
    # Dense text: a 60k-char hex dump is ~34k tokens (~$0.09 on the frontier tier). A
    # 4-characters-per-token guess says ~15k and would let it through.
    with pytest.raises(budget.BudgetExceeded):
        route("analyze this log dump. " + _HEX_DUMP, _stub)
    # Plain English the other way: 72k characters are ~12k tokens (~$0.04) - under the ceiling,
    # where the same guess (~18k tokens, ~$0.053) would have refused it.
    english = "analyze this: " + "The service returned an error while processing the request. " * 1200
    assert route(english, _stub).tier == "large"


# --- 13. THE CAPS: the iteration cap stops a diagnoser that never converges ---

def test_diagnosis_is_retried_inside_the_iteration_budget():
    attempts = []

    def flaky(alert):
        attempts.append(1)
        if len(attempts) < 3:
            raise sre.UnusableDiagnosis("not JSON")
        return sre.rule_diagnose(alert)

    action = sre.handle_alert(_ALERT, flaky)
    assert len(attempts) == 3 and action.status == "pending"


def test_diagnoser_that_never_converges_is_capped_and_failed():
    attempts = []

    def never(alert):
        attempts.append(1)
        raise sre.UnusableDiagnosis("not JSON")

    action = sre.handle_alert(_ALERT, never)
    assert len(attempts) == get_settings().max_iterations == 8
    assert action.status == "diagnosis_failed" and action.proposal is None
    assert action.result == "iteration_cap_exceeded (max 8)"
    r = client.post("/approve", json={"action_id": action.id, "approve": True, "approver": _APPROVER}, headers=_auth())
    assert r.status_code == 409 and r.json()["detail"]["error"] == "not_at_gate"


# --- 14. IDEMPOTENCY under concurrency, and the receipt ---

def test_concurrent_duplicate_alerts_create_exactly_one_action():
    barrier, receipts = threading.Barrier(20), []

    def deliver():
        barrier.wait()
        receipts.append(sre.accept_alert(_ALERT))

    threads = [threading.Thread(target=deliver) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(receipts) == 20                                   # every thread returned
    assert len({action.id for action, _ in receipts}) == 1
    assert sum(1 for _, duplicate in receipts if not duplicate) == 1
    assert len(sre.list_actions()) == 1 and queue.depth() == 1


def test_handle_alert_returns_its_own_action_when_a_job_is_queued_ahead():
    older, _ = sre.accept_alert(Alert(service="queue-worker", severity="medium",
                                      description="consumer lag backlog is growing"))
    newer = sre.handle_alert(_ALERT)
    assert newer.alert.service == "auth-service" and newer.status == "pending"
    assert sre.get_action(older.id).status == "pending"


def test_duplicate_receipt_reports_the_current_status():
    first = _post_alert(_ALERT_PAYLOAD).json()
    again = _post_alert(_ALERT_PAYLOAD).json()
    assert again["duplicate"] is True and again["action_id"] == first["action_id"]
    assert again["status"] == "pending"


def test_concurrent_approvals_execute_exactly_once():
    action = sre.handle_alert(_ALERT)
    runs = []

    def run(a):                                                  # the remediation, counted
        runs.append(a.id)
        return f"Executed: {a.proposal.action}"

    barrier, results = threading.Barrier(20), []

    def approve():
        barrier.wait()
        results.append(sre.decide(action.id, approve=True, run_fn=run).status)

    threads = [threading.Thread(target=approve) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 20                                    # every thread returned
    assert runs == [action.id]                                   # one approval, one execution
    assert sre.get_action(action.id).status == "executed"
    assert all(s in ("approved", "executed") for s in results)


def test_the_auto_run_claims_the_action_so_a_human_approve_cannot_run_it_again(monkeypatch):
    monkeypatch.setenv("APPROVAL_REQUIRED", "false")
    get_settings.cache_clear()
    runs = []

    def run(action):                                             # the remediation, counted
        runs.append(action.id)
        if len(runs) == 1:
            sre.decide(action.id, approve=True)                  # a human approves mid-run
        return f"Executed: {action.proposal.action}"

    monkeypatch.setattr(sre, "_simulated_run", run)
    action = sre.handle_alert(_ALERT)
    assert action.status == "executed" and runs == [action.id]  # one run, not two


# --- 15. DEDUPE AGAINST OPEN INCIDENTS ONLY ---

def test_an_alert_after_its_incident_is_decided_opens_a_new_action():
    for decided in ("executed", "rejected", "undone", "diagnosis_failed"):
        sre.reset_actions()
        first = sre.handle_alert(_ALERT)
        if decided == "diagnosis_failed":
            first.status = "diagnosis_failed"
            store.save(first)
        else:
            sre.decide(first.id, approve=decided != "rejected")
            if decided == "undone":
                sre.undo(first.id)
        again, duplicate = sre.accept_alert(_ALERT)
        assert duplicate is False and again.id != first.id, decided
        assert [a.id for a in sre.list_actions()] == [first.id, again.id]


def test_a_more_severe_repeat_escalates_the_open_action():
    first = sre.handle_alert(_ALERT)                           # high -> blast radius low
    assert (first.alert.severity, first.proposal.blast_radius) == ("high", "low")
    again, duplicate = sre.accept_alert(_ALERT.model_copy(update={"severity": "critical"}))
    assert duplicate is True and again.id == first.id
    stored = sre.get_action(first.id)
    assert (stored.alert.severity, stored.proposal.blast_radius) == ("critical", "high")
    calmer, _ = sre.accept_alert(_ALERT.model_copy(update={"severity": "low"}))
    assert sre.get_action(first.id).alert.severity == "critical"   # never lowered by a repeat


def test_an_escalation_re_rates_a_proposal_waiting_for_a_retry():
    def broken(_action):
        raise RuntimeError("platform API returned 503")

    first = sre.handle_alert(_ALERT.model_copy(update={"severity": "medium"}))
    assert sre.decide(first.id, approve=True, run_fn=broken).status == "execution_failed"
    sre.accept_alert(_ALERT.model_copy(update={"severity": "critical"}))
    stored = sre.get_action(first.id)
    assert (stored.alert.severity, stored.proposal.blast_radius) == ("critical", "high")


def test_two_different_incidents_never_share_a_fingerprint():
    one = Alert(service="a|b", severity="high", description="c disk full")
    two = Alert(service="a", severity="high", description="b|c disk full")
    assert sre.fingerprint(one) != sre.fingerprint(two)
    assert sre.accept_alert(one)[1] is False and sre.accept_alert(two)[1] is False


def test_the_audit_trail_lists_actions_in_the_order_they_arrived():
    services = [f"svc-{i}" for i in range(6)]
    for svc in services:
        sre.accept_alert(Alert(service=svc, severity="low", description="p95 latency up"))
    assert [a.alert.service for a in sre.list_actions()] == services


def test_an_escalation_during_the_diagnosis_is_kept(monkeypatch):
    def slow_diagnoser(alert):
        sre.accept_alert(alert.model_copy(update={"severity": "critical"}))   # lands mid-job
        return sre.rule_diagnose(alert)
    action = sre.handle_alert(_ALERT, diagnose_fn=slow_diagnoser)
    assert action.status == "pending"
    assert (action.alert.severity, action.proposal.blast_radius) == ("critical", "high")


# --- 16. THE COST MEASUREMENT MIDDLEWARE ---

def test_middleware_meters_concurrent_requests_separately(monkeypatch):
    monkeypatch.setattr(llm, "complete", _stub)
    tasks = ["Classify ticket %d: bug or feature?" % i if i % 2 else
             "Analyze the root cause of outage %d." % i for i in range(10)]
    seen = []

    def call(task):
        r = client.post("/route", json={"task": task})
        seen.append((r.headers[COST_HEADER], f"{r.json()['cost_usd']:.6f}"))

    threads = [threading.Thread(target=call, args=(t,)) for t in tasks]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(seen) == 10 and all(header == body for header, body in seen)
    assert len({body for _, body in seen}) == 2       # two tiers, two different costs


def test_the_cost_header_marks_a_local_hit_at_zero_and_skips_the_202(monkeypatch):
    monkeypatch.setattr(llm, "complete", _stub)
    task = {"task": "Classify this: bug or feature?"}
    first = client.post("/route", json=task)
    again = client.post("/route", json=task)
    assert float(first.headers[COST_HEADER]) > 0
    assert again.json()["cache"] == "local" and again.headers[COST_HEADER] == "0.000000"
    assert COST_HEADER not in _post_alert(_ALERT_PAYLOAD).headers     # nothing bought in-request
    assert COST_HEADER not in client.get("/health").headers           # nor by an unbilled route


# --- 17. THE WEEKLY REPORT: the last 7 days, nothing older ---

def test_weekly_report_covers_the_last_seven_days():
    now = datetime.now(timezone.utc)
    ledger = get_ledger()
    ledger.record(CostRecord(tier="small", model="m", prompt_tokens=10, completion_tokens=5,
                             cost_usd=0.001, cache="none", at=now - timedelta(days=8)))
    ledger.record(CostRecord(tier="small", model="m", prompt_tokens=10, completion_tokens=5,
                             cost_usd=0.002, cache="none", at=now - timedelta(days=1)))
    report = ledger.report(now=now)
    assert report.window_days == 7
    assert report.period_end - report.period_start == timedelta(days=7)
    assert report.total_requests == 1 and report.total_cost_usd == 0.002


# --- 18. PRICING: by model id, from the price list ---

# A snapshot nobody has priced yet - fictional on purpose, so the test never goes stale.
_UNPRICED = "gpt-5.4-nano-2099-01-01"


def test_a_model_missing_from_the_price_list_bills_at_the_highest_listed_price(monkeypatch):
    monkeypatch.setenv("SMALL_MODEL", _UNPRICED)                     # a silent re-pin
    get_settings.cache_clear()
    resp = route("Classify this ticket: bug or feature?", _stub)
    frontier = get_settings().model_prices[get_settings().large_model]
    assert resp.model == _UNPRICED
    assert resp.cost_usd == round((100 * frontier.input + 50 * frontier.output) / 1_000_000, 6)
    assert resp.saved_usd == 0                                     # the savings vanish


def test_the_eval_gate_fails_a_cost_regression_its_accuracy_cannot_see(monkeypatch, capsys):
    import eval_run
    assert eval_run.main() == 0
    capsys.readouterr()
    monkeypatch.setenv("SMALL_MODEL", get_settings().large_model)   # simple tasks on the frontier
    get_settings.cache_clear()
    assert eval_run.main() == 1
    out = capsys.readouterr().out
    assert "accuracy    : 10/10" in out                            # every task still routed right
    assert "savings 13.5% below the 40% floor" in out


def test_startup_warns_about_a_tier_pin_missing_from_the_price_list(monkeypatch, caplog):
    from app.cost import unpriced_models
    assert unpriced_models() == []                                 # the shipped pins are all listed
    monkeypatch.setenv("SMALL_MODEL", _UNPRICED)
    get_settings.cache_clear()
    with caplog.at_level(logging.WARNING, logger="app.cost"):
        with TestClient(app):                                      # runs the lifespan startup
            pass
    assert f"no price listed for model {_UNPRICED}" in caplog.text
    assert get_settings().large_model in caplog.text               # names the price it falls back to
    assert "under-billed" in caplog.text                           # and the limit of that fallback


def test_provider_cached_tokens_bill_at_the_cached_input_price():
    def stub(_p, _m):
        return LLMResult(text="ok", prompt_tokens=100, completion_tokens=50,
                         cached_tokens=80, reasoning_tokens=10)
    resp = route("Classify this ticket: bug or feature?", stub)
    nano = get_settings().model_prices[get_settings().small_model]
    assert resp.cost_usd == round((20 * nano.input + 80 * nano.cached_input + 50 * nano.output) / 1_000_000, 6)
    assert (resp.cached_tokens, resp.reasoning_tokens) == (80, 10) and resp.cache == "provider"


def test_llm_complete_keeps_every_token_count_the_api_reports(monkeypatch):
    import openai
    from types import SimpleNamespace as NS

    class Usage(NS):
        def model_dump(self):
            return {"prompt_tokens": 70, "completion_tokens": 30, "total_tokens": 100,
                    "prompt_tokens_details": {"cached_tokens": 64},
                    "completion_tokens_details": {"reasoning_tokens": 12}}

    usage = Usage(prompt_tokens=70, completion_tokens=30,
                  prompt_tokens_details=NS(cached_tokens=64),
                  completion_tokens_details=NS(reasoning_tokens=12))
    reply = NS(choices=[NS(message=NS(content="hi"), finish_reason="stop")], usage=usage)
    closed = []
    monkeypatch.setattr(openai, "OpenAI", _openai_client(lambda **_: reply, closed=closed))
    r = llm.complete("p", "gpt-5.4-nano-2026-03-17")
    assert (r.prompt_tokens, r.cached_tokens, r.completion_tokens, r.reasoning_tokens) == (70, 64, 30, 12)
    assert r.usage["total_tokens"] == 100 and r.finish_reason == "stop"
    assert closed == [None]                         # the client is closed after a good call too


# --- 19. MODEL FAILURES: a hung call is cut off, a provider failure is a 502, our own bug a 500 ---

@pytest.mark.parametrize("raised, expected", [
    ("timeout", llm.ModelTimeout),
    ("connection", llm.ModelError),
    ("status", llm.ModelError),                     # e.g. a 429 rate limit
])
def test_llm_maps_every_provider_error_and_closes_its_client(monkeypatch, raised, expected):
    import httpx
    import openai
    request = httpx.Request("POST", "http://x")
    error = {"timeout": openai.APITimeoutError(request=request),
             "connection": openai.APIConnectionError(request=request),
             "status": openai.RateLimitError("rate limited", body=None,
                                             response=httpx.Response(429, request=request))}[raised]

    def create(**_):
        raise error

    seen, closed = {}, []
    monkeypatch.setattr(openai, "OpenAI", _openai_client(create, seen, closed))
    with pytest.raises(llm.ModelError) as info:
        llm.complete("p", "gpt-5.4-nano-2026-03-17")
    assert type(info.value) is expected
    assert seen["timeout"] == get_settings().model_timeout_s == 30.0 and seen["max_retries"] == 0
    assert closed == [type(error)]                  # closed even though the call failed


@pytest.mark.parametrize("error, status", [
    (llm.ModelError("Incorrect API key provided: sk-...abcd"), 502),   # the provider refused
    (llm.ModelTimeout(30.0), 504),                  # the model ran past its timeout
    (ValueError("our own mistake"), 500),           # a bug in CostGuard - never blamed on the model
])
def test_route_maps_each_failure_to_its_status(monkeypatch, error, status):
    def fail(_p, _m):
        raise error
    monkeypatch.setattr(llm, "complete", fail)
    r = TestClient(app, raise_server_exceptions=False).post(
        "/route", json={"task": "Classify this: bug or feature?"})
    assert r.status_code == status
    assert get_ledger().report().total_requests == 0 and COST_HEADER not in r.headers
    if status == 504:
        assert r.json()["detail"]["error"] == "model_timeout"
    if status == 502:                               # never the provider's text: it can name the key
        assert r.json()["detail"] == {"error": "model_call_failed"}


# --- 20. REVERSIBILITY: an undo, a compensating action, or honestly none ---

_DISK = Alert(service="log-store", severity="medium", description="disk is 95% full, no space soon")


def test_every_proposal_names_how_it_is_reversed():
    kinds = {c["service"]: sre.propose(Alert(**{k: v for k, v in c.items() if k != "expect"})).reversibility
             for c in _replay_set()}
    assert kinds == {"auth-service": "undo", "api-gateway": "compensating", "queue-worker": "undo"}
    one_way = sre.propose(_DISK)
    assert one_way.reversibility == "none" and one_way.undo_action is None


def test_undo_runs_the_reversal_of_an_executed_action():
    action = sre.handle_alert(_ALERT)
    sre.decide(action.id, approve=True)
    r = client.post("/undo", json={"action_id": action.id, "approver": _APPROVER}, headers=_auth())
    assert r.status_code == 200 and r.json()["status"] == "undone"
    assert "Undone: Scale in auth-service by one replica" in r.json()["result"]
    again = client.post("/undo", json={"action_id": action.id, "approver": _APPROVER}, headers=_auth())
    assert again.status_code == 200 and again.json()["result"] == r.json()["result"]   # no-op
    assert sre.decide(action.id, approve=True).status == "undone"                      # still decided


def test_undo_refuses_a_one_way_action_and_anything_not_executed():
    one_way = sre.handle_alert(_DISK)
    assert client.post("/undo", json={"action_id": one_way.id, "approver": _APPROVER}, headers=_auth()).status_code == 409
    sre.decide(one_way.id, approve=True)
    r = client.post("/undo", json={"action_id": one_way.id, "approver": _APPROVER}, headers=_auth())
    assert r.status_code == 409 and r.json()["detail"]["error"] == "not_reversible"
    pending = sre.handle_alert(_ALERT)
    r = client.post("/undo", json={"action_id": pending.id, "approver": _APPROVER}, headers=_auth())
    assert r.status_code == 409 and r.json()["detail"]["error"] == "not_executed"
    assert client.post("/undo", json={"action_id": "nope", "approver": _APPROVER}, headers=_auth()).status_code == 404
    assert client.post("/undo", json={"action_id": pending.id, "approver": _APPROVER}).status_code == 401


def test_concurrent_undos_run_the_reversal_once():
    action = sre.handle_alert(_ALERT)
    sre.decide(action.id, approve=True)
    runs = []

    def reverse(a):                                              # the reversal, counted
        runs.append(a.id)
        return f"Undone: {a.proposal.undo_action}"

    barrier, results = threading.Barrier(20), []

    def go():
        barrier.wait()
        results.append(sre.undo(action.id, undo_fn=reverse).status)

    threads = [threading.Thread(target=go) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    final = sre.get_action(action.id)
    assert len(results) == 20                                    # every thread returned
    assert runs == [action.id]                                   # twenty undos, one reversal
    assert final.status == "undone" and final.result.count("Undone:") == 1


def test_a_reversal_that_fails_leaves_the_action_executed():
    action = sre.handle_alert(_ALERT)
    sre.decide(action.id, approve=True)

    def broken(_a):
        raise RuntimeError("platform API returned 503")

    failed = sre.undo(action.id, undo_fn=broken)
    assert failed.status == "executed" and "Undo failed: platform API returned 503" in failed.result
    assert sre.undo(action.id).status == "undone"                # the remediation is still undoable


# --- 21. THE ON-CALL CHECK: who decided is verified and recorded ---

def test_decisions_need_an_on_call_approver_and_record_who_it_was():
    action = sre.handle_alert(_ALERT)
    for who in (None, "not-an-email", "ceo@evil.example"):
        body = {"action_id": action.id, "approve": True} | ({"approver": who} if who else {})
        r = client.post("/approve", json=body, headers=_auth())
        assert r.status_code == 403 and r.json()["detail"]["error"] == "not_on_call"
    assert sre.get_action(action.id).status == "pending"            # nothing ran
    r = client.post("/approve", json={"action_id": action.id, "approve": True,
                                      "approver": " OnCall@Example.com "}, headers=_auth())
    assert r.status_code == 200 and r.json()["decided_by"] == "oncall@example.com"
    r = client.post("/undo", json={"action_id": action.id, "approver": "ceo@evil.example"},
                    headers=_auth())
    assert r.status_code == 403 and sre.get_action(action.id).status == "executed"
    r = client.post("/undo", json={"action_id": action.id, "approver": _APPROVER}, headers=_auth())
    assert r.status_code == 200 and r.json()["undone_by"] == _APPROVER


# --- 22. DIAGNOSIS SPEND: every diagnosis attempt is in the ledger ---

def _fake_openai(monkeypatch, replies, prompt_tokens=120, completion_tokens=40):
    """`openai.OpenAI` replaced by a client that answers with `replies` in turn - no network."""
    import openai
    from types import SimpleNamespace as NS
    replies = iter(replies)

    class Usage(NS):
        def model_dump(self):
            return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens}

    def create(**_):
        return NS(choices=[NS(message=NS(content=next(replies)), finish_reason="stop")],
                  usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens))

    monkeypatch.setattr(openai, "OpenAI", _openai_client(create))


def test_every_diagnosis_attempt_is_billed_and_reported_on_its_own_line(monkeypatch):
    good = json.dumps({"summary": "s", "likely_cause": "pool exhausted", "confidence": 0.9})
    _fake_openai(monkeypatch, ["not json", good])                  # one unusable, one usable
    action = sre.handle_alert(_ALERT, diagnose_fn=llm.diagnose)
    assert action.status == "pending"
    rep = get_ledger().report()
    frontier = get_settings().model_prices[get_settings().large_model]
    one = round((120 * frontier.input + 40 * frontier.output) / 1_000_000, 6)
    assert rep.diagnosis_calls == 2 and rep.diagnosis_cost_usd == round(2 * one, 6)
    assert rep.total_requests == 0 and rep.saved_pct == 0.0        # the routing block is untouched
    monkeypatch.setattr(llm, "complete", _stub)
    client.post("/route", json={"task": "Classify this: bug or feature?"})
    rep = get_ledger().report()
    assert rep.total_requests == 1
    assert rep.total_spend_usd == round(rep.total_cost_usd + rep.diagnosis_cost_usd, 6)


@pytest.mark.parametrize("cause", [None, 42, ["a", "b"], "   "])
def test_a_root_cause_that_is_not_text_is_asked_again(monkeypatch, cause):
    bad = json.dumps({"summary": "s", "likely_cause": cause, "confidence": 0.9})
    good = json.dumps({"summary": {"k": 1}, "likely_cause": "pool exhausted", "confidence": 0.9})
    _fake_openai(monkeypatch, [bad, good])
    diagnosis = sre.handle_alert(_ALERT, diagnose_fn=llm.diagnose).diagnosis
    assert (diagnosis.likely_cause, diagnosis.diagnosed_by) == ("pool exhausted", "llm")
    assert diagnosis.summary == "HIGH on auth-service"       # a summary that is not text: headline
    assert get_ledger().report().diagnosis_calls == 2        # the bad reply billed, then re-asked


def test_one_alerts_diagnosis_attempts_together_stay_under_the_cost_ceiling(monkeypatch):
    from app import main
    dense = Alert(service="auth-service", severity="high",
                  description="p95 latency spiked; trace " + _HEX_DUMP[:3970])   # ~2.3k tokens
    # every attempt is billed ~$0.0095 and never usable - left alone, 8 of them cost ~$0.076
    _fake_openai(monkeypatch, ["not json"] * 8, prompt_tokens=2000, completion_tokens=300)
    action = sre.handle_alert(dense, diagnose_fn=main._diagnose)
    rep = get_ledger().report()
    assert rep.diagnosis_calls == 5                                   # the 6th would cross $0.05
    assert rep.diagnosis_cost_usd <= get_settings().cost_ceiling_usd
    assert action.status == "pending"                                  # the rule engine answered
    assert action.diagnosis.likely_cause == sre.rule_diagnose(dense).likely_cause


def test_live_diagnosis_falls_back_to_the_rule_engine_when_the_model_is_down(monkeypatch):
    from app import main
    def down(_alert):
        raise llm.ModelError("connection refused")
    monkeypatch.setattr(llm, "diagnose", down)
    action = sre.handle_alert(_ALERT, diagnose_fn=main._diagnose)
    assert action.status == "pending"
    assert action.diagnosis.likely_cause == sre.rule_diagnose(_ALERT).likely_cause


def test_every_diagnosis_says_which_engine_answered(monkeypatch):
    from app import main
    assert sre.handle_alert(_ALERT).diagnosis.diagnosed_by == "rules"          # the default
    sre.reset_actions()
    good = json.dumps({"summary": "s", "likely_cause": "pool exhausted", "confidence": 0.9})
    _fake_openai(monkeypatch, [good])
    assert sre.handle_alert(_ALERT, main._diagnose).diagnosis.diagnosed_by == "llm"
    sre.reset_actions()

    def down(_alert):
        raise llm.ModelError("connection refused")

    monkeypatch.setattr(llm, "diagnose", down)                                # the fallback
    assert sre.handle_alert(_ALERT, main._diagnose).diagnosis.diagnosed_by == "rules"


# --- 23. EXECUTION FAILURE: approved, the run raised - the incident stays open ---

def test_a_failed_execution_stays_open_until_a_human_retries_or_rejects():
    def broken(_action):
        raise RuntimeError("platform API returned 503")

    action = sre.handle_alert(_ALERT)
    failed = sre.decide(action.id, approve=True, run_fn=broken)
    assert failed.status == "execution_failed" and "503" in failed.result
    again, duplicate = sre.accept_alert(_ALERT)                   # still open: deduped
    assert duplicate is True and again.id == action.id
    r = client.post("/undo", json={"action_id": action.id, "approver": _APPROVER}, headers=_auth())
    assert r.status_code == 409 and r.json()["detail"]["error"] == "not_executed"
    assert sre.decide(action.id, approve=True).status == "executed"        # the approved retry

    other = sre.handle_alert(Alert(service="orders-db", severity="high",
                                   description="database connection pool exhausted"))
    sre.decide(other.id, approve=True, run_fn=broken)
    closed = sre.decide(other.id, approve=False)                           # or give up on it
    assert closed.status == "rejected" and sre.accept_alert(
        Alert(service="orders-db", severity="high",
              description="database connection pool exhausted"))[1] is False


# --- 24. SETTINGS and SIGNATURES: fail loud, match whole words ---

def test_alert_categories_match_whole_words_in_the_description_only():
    def category(service, description):
        return sre._categorize(Alert(service=service, severity="low", description=description))
    assert category("hvac", "server room temperature alarm") == "unknown"     # not "oom"
    assert category("web", "feature flag toggled") == "unknown"               # not "lag"
    assert category("queue-worker", "cpu at 90%") == "unknown"                # not the name
    assert category("pod", "container OOMKilled twice") == "memory"
    assert category("svc", "consumers lagging behind") == "queue"
    assert category("edge", "a spike in 5xxs after the deploy") == "bad_deploy"


@pytest.mark.parametrize("description, expected", [
    ("request volume doubled after the campaign", "saturation"),     # load, not a disk volume
    ("disk volume is 95% full", "disk"),
    ("thread pool exhausted on the web tier", "unknown"),           # not the DB pool
    ("upstream connection refused", "unknown"),
    ("database connection pool exhausted, clients waiting", "db_pool"),
    ("no spacing in log lines", "unknown"),                         # "no space" is a noun phrase
    ("responses are slower than usual", "saturation"),
    ("upstream calls timing out", "saturation"),
    ("jobs time out after 30s", "saturation"),
    ("requests timed-out at the edge", "saturation"),
    ("TLS handshake error on ingress", "bad_deploy"),
    # a named cause beats the symptom it produces
    ("disk full - no space left, writes erroring", "disk"),
    ("Out of memory error on worker pods", "memory"),
    ("database connection pool exhausted, queries timing out", "db_pool"),
    ("consumer lag growing, processing is slow", "queue"),
    ("java heap exhausted, requests slow", "memory"),
    # and a busy database or a consumer-facing API is load, not the pool or a queue
    ("database CPU at 95%, queries slow", "saturation"),
    ("consumer API responses are slower than usual", "saturation"),
])
def test_alert_cues_fire_on_the_incident_they_name(description, expected):
    alert = Alert(service="svc", severity="low", description=description)
    assert sre._categorize(alert) == expected


def test_settings_refuse_bad_config(monkeypatch):
    from pydantic import ValidationError
    from app.config import Settings
    monkeypatch.delenv("DB_PATH")
    with pytest.raises(ValidationError, match="db_path"):
        Settings(_env_file=None)                                   # no .env, no DB_PATH -> refuse
    for field, bad in (("model_prices", {}), ("approve_token", "töken"), ("webhook_secret", "")):
        with pytest.raises(ValidationError, match=field):          # töken: not an RFC 6750 token
            Settings(_env_file=None, db_path="x.db", **{field: bad})


# --- 25. EDGE CASES: odd input is the caller's error, never a crash ---

def test_a_signed_body_that_is_not_utf8_is_a_422_not_a_500():
    raw = b"\xff\xfe"
    r = TestClient(app, raise_server_exceptions=False).post(
        "/webhook/alert", content=raw, headers=_sig_headers(raw))
    assert r.status_code == 422 and r.json()["detail"]["error"] == "body_not_utf8"
    assert sre.list_actions() == []


def test_a_body_is_refused_before_it_is_read_when_it_is_too_big_or_unsized(monkeypatch):
    calls = _spy_generate(monkeypatch)
    big = b'{"service": "x", "severity": "low", "description": "' + b"a" * 1_048_576 + b'"}'
    r = client.post("/webhook/alert", content=big, headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and r.json()["detail"]["error"] == "body_too_large"   # not a 401

    def chunked():                                                # no Content-Length at all
        yield b'{"task": "Classify this: bug or feature?"}'

    r = client.post("/route", content=chunked(), headers={"Content-Type": "application/json"})
    assert r.status_code == 411 and calls == []


def test_whitespace_alone_is_not_a_task_or_an_alert(monkeypatch):
    calls = _spy_generate(monkeypatch)
    for task in ("   ", "\n\t "):
        assert client.post("/route", json={"task": task}).status_code == 422
    assert calls == []                                            # nothing reached the model
    for field in ("service", "description"):
        r = _post_alert(_ALERT_PAYLOAD | {field: "   "})
        assert r.status_code == 422, field
    assert sre.list_actions() == []


@pytest.mark.parametrize("path, body", [
    ("/route", '{"task": "\\ud800 classify this"}'),
    ("/approve", '{"action_id": "\\udc00", "approve": true, "approver": "oncall@example.com"}'),
    ("/undo", '{"action_id": "\\udc00", "approver": "oncall@example.com"}'),
])
def test_a_lone_surrogate_in_a_request_is_a_422_not_a_500(path, body):
    # JSON can escape half of a UTF-16 pair on its own - not a character, so it can never be
    # stored, logged or sent on. The caller's error, and the 422 does not echo it back.
    r = TestClient(app, raise_server_exceptions=False).post(
        path, content=body.encode(), headers={"Content-Type": "application/json", **_auth()})
    assert r.status_code == 422
    assert all("input" not in error for error in r.json()["detail"])


def test_a_task_containing_special_token_text_is_counted_as_plain_text(monkeypatch):
    monkeypatch.setattr(llm, "complete", _stub)
    r = client.post("/route", json={"task": "Classify this: <|endoftext|> bug or feature?"})
    assert r.status_code == 200
    assert budget.count_input_tokens(["<|endoftext|>"]) > 1 + budget.CHAT_FRAMING_TOKENS


# --- 26. RESTART RECOVERY: a process that dies mid-step strands nothing ---

def test_a_run_cut_off_by_a_restart_comes_back_as_execution_failed():
    action = sre.handle_alert(_ALERT)

    def killed(_action):
        raise SystemExit("the process died mid-run")

    with pytest.raises(SystemExit):
        sre.decide(action.id, approve=True, run_fn=killed)
    assert sre.get_action(action.id).status == "approved"            # claimed, never finished
    store.reset_connection()                                          # the restart
    sre.recover_interrupted()
    recovered = sre.get_action(action.id)
    assert recovered.status == "execution_failed" and "interrupted" in recovered.result
    assert sre.decide(action.id, approve=True).status == "executed"   # a human retries it


def test_an_alert_still_queued_at_a_restart_is_diagnosed_on_startup():
    action, _ = sre.accept_alert(_ALERT)
    queue.reset()                                     # the in-memory queue dies with the process
    store.reset_connection()
    with TestClient(app):                             # startup runs the recovery
        deadline = time.monotonic() + 5
        while sre.get_action(action.id).status == "accepted" and time.monotonic() < deadline:
            time.sleep(0.02)
    assert sre.get_action(action.id).status == "pending"
