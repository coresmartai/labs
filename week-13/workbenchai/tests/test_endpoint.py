"""Smoke + contract tests for the integrative build - no real API calls,
no network, no GPU.

Tests pin the invariants Week 13 relies on:
  - the SSE stream emits all four content frame types and a terminal [DONE]
  - tool calls are model-driven: an unrelated question gets none at all
  - a side-effecting tool NEVER runs during the stream (only via /approve)
  - deny executes nothing; approve executes once
  - feedback writes a row; a thumbs-down/correction queues an offline eval signal
"""
import json

from fastapi.testclient import TestClient

from app import feedback as fb_store
from app.main import app
from app import tools
from app.tools import execute_tool

client = TestClient(app)


def _frames(question: str) -> list[dict]:
    """Drive /chat/stream and parse the SSE frames into dicts."""
    r = client.post("/chat/stream", json={"question": question})
    assert r.status_code == 200
    # The blank line between frames IS the SSE contract - a spec-compliant client
    # never fires an event without it. Assert it on the raw bytes before parsing,
    # so a broken delimiter fails here instead of passing silently.
    raw = r.text
    assert raw.endswith("\n\n"), "stream must end with a blank-line-terminated frame"
    for chunk in raw.split("\n\n"):
        if not chunk:
            continue
        assert chunk.startswith("data: "), f"not an SSE frame: {chunk[:40]!r}"
        assert "\n" not in chunk, f"frame not blank-line terminated: {chunk[:40]!r}"
    out = []
    for line in r.text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            out.append({"type": "__done_marker__"})
            continue
        out.append(json.loads(payload))
    return out


def _restart_count(service: str) -> int:
    """Restarts recorded for `service` in the real in-process service registry."""
    return tools._SERVICE_STATE.get(service, {}).get("restart_count", 0)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model"] == "gpt-5.4-mini-2026-03-17"


def test_empty_question_rejected():
    r = client.post("/chat/stream", json={"question": "   "})
    assert r.status_code == 422


def test_stream_emits_all_frame_types():
    frames = _frames("billing-api is down")
    types = {f["type"] for f in frames}
    assert {"tool_call", "token", "citation", "approval_required", "done"} <= types
    assert frames[-1]["type"] == "__done_marker__"


def test_stream_skips_tools_for_unrelated_question():
    """Proof the tool schedule is model-driven, not fixed: a question that
    doesn't match the runbook corpus gets zero tool_call/approval_required
    frames - the model chooses not to call anything."""
    frames = _frames("what's your favorite color?")
    types = {f["type"] for f in frames}
    assert types == {"token", "done", "__done_marker__"}


def test_stream_never_executes_side_effecting_tool():
    # Watch the real side effect, not just the frames: an execution that forgot
    # to emit a trace would be invisible to a frames-only assertion.
    before = _restart_count("billing-api")

    # The only tool that runs inside the stream is the read-only search_runbook.
    frames = _frames("billing-api is down")
    tool_calls = [f for f in frames if f["type"] == "tool_call"]
    # all() over an empty list is True, so the search has to have happened at all
    # before "only search_runbook ran" means anything.
    assert tool_calls
    assert all(f["trace"]["name"] == "search_runbook" for f in tool_calls)
    # The restart shows up only as a parked approval request, not an execution.
    approvals = [f for f in frames if f["type"] == "approval_required"]
    assert approvals and approvals[0]["action"]["tool"] == "restart_service"
    # ...and the service really was not restarted.
    assert _restart_count("billing-api") == before


def test_approve_executes_once_deny_executes_nothing():
    before = _restart_count("billing-api")
    frames = _frames("billing-api is down")
    action = next(f for f in frames if f["type"] == "approval_required")["action"]

    # Deny path: nothing executes. `executed: False` is built by the deny branch
    # itself, so trust the registry instead of the branch's own report.
    r = client.post("/approve", json={"action_id": action["action_id"], "decision": "deny"})
    assert r.status_code == 200
    assert r.json()["executed"] is False
    assert _restart_count("billing-api") == before

    # The action was consumed - a second decision 404s (no double-execute).
    r2 = client.post("/approve", json={"action_id": action["action_id"], "decision": "approve"})
    assert r2.status_code == 404
    assert _restart_count("billing-api") == before

    # Approve path: runs the tool exactly once, not zero times and not twice.
    fresh = next(f for f in _frames("billing-api is down")
                 if f["type"] == "approval_required")["action"]
    r3 = client.post("/approve", json={"action_id": fresh["action_id"], "decision": "approve"})
    assert r3.status_code == 200
    assert r3.json()["executed"] is True
    assert _restart_count("billing-api") == before + 1


def test_approve_runs_the_tool():
    frames = _frames("billing-api is down")
    action = next(f for f in frames if f["type"] == "approval_required")["action"]
    r = client.post("/approve", json={"action_id": action["action_id"], "decision": "approve"})
    assert r.status_code == 200
    body = r.json()
    assert body["executed"] is True
    assert body["result"]["restarted"] is True


def test_unknown_tool_returns_error_envelope():
    result = execute_tool("nonexistent", {})
    assert result["success"] is False
    assert result["error"] == "unknown_tool"


def test_feedback_down_queues_eval_signal():
    payload = {
        "message_id": "abc123",
        "question": "billing-api is down",
        "answer": "Clear the logs [1]. Then inspect logrotate [2].",
        "rating": "down",
        "correction": "Disk was full because of a core dump, not logs.",
    }
    r = client.post("/feedback", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["stored"] is True
    assert body["eval_signal_queued"] is True

    # The offline eval case landed, BreakRAG-shaped, with the citation markers.
    sig = client.get("/eval/signals").json()["signals"]
    assert sig and sig[-1]["message_id"] == "abc123"
    assert sig[-1]["citations"] == ["[1]", "[2]"]


def test_feedback_up_does_not_queue_signal():
    payload = {
        "message_id": "ok999",
        "question": "billing-api is down",
        "answer": "Clear the logs [1].",
        "rating": "up",
        "correction": None,
    }
    r = client.post("/feedback", json=payload)
    assert r.json()["eval_signal_queued"] is False
