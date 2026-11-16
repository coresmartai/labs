"""Contract tests for WorkbenchAI's invariants, carried into PRCopilot.

These pass on the starter as shipped. If one fails, you broke something that
already worked; fix that before you touch your task.
"""
import json

from fastapi.testclient import TestClient

from app import tools
from app.main import app
from app.tools import execute_tool

client = TestClient(app)
PR_Q = "Review PR 142 please"


def frames(question: str) -> list[dict]:
    """Drive /chat/stream and parse the SSE frames into dicts."""
    r = client.post("/chat/stream", json={"question": question})
    assert r.status_code == 200
    raw = r.text
    assert raw.endswith("\n\n"), "stream must end with a blank-line-terminated frame"
    for chunk in raw.split("\n\n"):
        if chunk:
            assert chunk.startswith("data: "), f"not an SSE frame: {chunk[:40]!r}"
            assert "\n" not in chunk, f"frame not blank-line terminated: {chunk[:40]!r}"
    out = []
    for line in raw.splitlines():
        if line.startswith("data: "):
            payload = line[6:]
            out.append({"type": "__done_marker__"} if payload == "[DONE]" else json.loads(payload))
    return out


def pending_action(question: str = PR_Q) -> dict:
    return next(f for f in frames(question) if f["type"] == "approval_required")["action"]


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_empty_question_rejected():
    assert client.post("/chat/stream", json={"question": "   "}).status_code == 422


def test_stream_emits_all_frame_types():
    fs = frames(PR_Q)
    assert {"tool_call", "token", "citation", "approval_required", "done"} <= {f["type"] for f in fs}
    assert fs[-1]["type"] == "__done_marker__"


def test_off_topic_question_calls_no_tools():
    types = {f["type"] for f in frames("what is your favourite colour?")}
    assert types == {"token", "done", "__done_marker__"}


def test_gated_tool_never_runs_inside_the_stream():
    before = len(tools._POSTED)
    fs = frames(PR_Q)
    calls = [f for f in fs if f["type"] == "tool_call"]
    assert calls and all(f["trace"]["name"] != "post_review_comment" for f in calls)
    approvals = [f for f in fs if f["type"] == "approval_required"]
    assert approvals and approvals[0]["action"]["tool"] == "post_review_comment"
    assert len(tools._POSTED) == before


def test_approve_once_deny_none():
    before = len(tools._POSTED)
    a = pending_action()
    r = client.post("/approve", json={"action_id": a["action_id"], "decision": "deny"})
    assert r.status_code == 200 and r.json()["executed"] is False
    assert client.post("/approve", json={"action_id": a["action_id"], "decision": "approve"}).status_code == 404
    assert len(tools._POSTED) == before

    b = pending_action()
    r = client.post("/approve", json={"action_id": b["action_id"], "decision": "approve"})
    assert r.status_code == 200 and r.json()["executed"] is True
    assert r.json()["result"]["posted"] is True
    assert len(tools._POSTED) == before + 1


def test_unknown_tool_returns_error_envelope():
    result = execute_tool("nonexistent", {})
    assert result["success"] is False and result["error"] == "unknown_tool"


def test_list_changed_files_reads_the_pr():
    r = execute_tool("list_changed_files", {})
    assert r["success"] and r["pr_number"] == 142
    assert [f["path"] for f in r["files"]] == ["app/payments.py", "app/config.py", "tests/test_payments.py"]


def test_feedback_down_queues_eval_signal():
    payload = {"message_id": "abc123", "question": PR_Q,
               "answer": "MAX_RETRIES is a str [1]. The bare except hides faults [2].",
               "rating": "down", "correction": "The bare except is the bigger problem."}
    body = client.post("/feedback", json=payload).json()
    assert body["stored"] is True and body["eval_signal_queued"] is True
    sig = client.get("/eval/signals").json()["signals"]
    assert sig[-1]["message_id"] == "abc123" and sig[-1]["citations"] == ["[1]", "[2]"]


def test_feedback_up_does_not_queue_signal():
    payload = {"message_id": "ok999", "question": PR_Q, "answer": "Looks fine [1].",
               "rating": "up", "correction": None}
    assert client.post("/feedback", json=payload).json()["eval_signal_queued"] is False
