"""Test fixtures - stub settings and the live LLM call so tests need no real
API key and never touch the network.

`stream_turn` is monkeypatched to a deterministic fake so tests are fast,
offline and reproducible. Everything downstream of the fake model call -
list_changed_files, read_diff, read_file, post_review_comment, execute_tool,
the gate, the feedback store - runs for real, so the tests exercise the actual
tool logic, not a canned double. The feedback DB and eval-signals file are
redirected into a tmp dir so tests never touch a real database.
"""
import json
import os
import re

# app.main reads settings at import time and openai_api_key has no default, so
# the key must be in the environment before any test module imports app.main.
os.environ.setdefault("OPENAI_API_KEY", "test-key")

import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app

# The [1] and [2] markers line up with the two hunks read_diff returns for
# app/payments.py, in order: [1] is lines 1-8 (the new MAX_RETRIES constant),
# [2] is lines 11-26 (the retry loop and its bare except).
FAKE_REVIEW = (
    "Two problems block this PR. MAX_RETRIES is read from the environment "
    "without an int cast, so any value set in the environment is a string and "
    "the comparison on the retry path raises TypeError [1]. The new bare "
    "except Exception turns every non-timeout error into a quiet "
    "{\"status\": \"failed\"}, which hides real gateway faults from the caller "
    "and from alerts [2]. I would like to leave a comment on line 7."
)

FAKE_COMMENT = {
    "path": "app/payments.py",
    "line": 7,
    "body": "Use config.CAPTURE_MAX_RETRIES here: os.environ.get returns a str when the variable is set.",
}


def _words(text):
    for chunk in re.findall(r"\S+\s*", text):
        yield {"type": "content", "delta": chunk}


def _fake_stream_turn(messages, tools):
    """Deterministic stand-in for app.llm.stream_turn.

    `messages` length tells us the turn: 2 (system + user) is the first call;
    longer means a tool result from the previous turn is already appended.
    Scenarios are chosen by words in the question:
      - "loop forever": always asks for another tool, so the loop runs out (TASK 4)
      - "long answer":  stops with finish_reason "length" mid-answer (TASK 4)
      - PR words:       read_diff, then the review plus a comment proposal
      - anything else:  a plain answer, no tools
    """
    q = messages[1]["content"].lower()

    if "loop forever" in q:
        n = len(messages)
        yield {"type": "turn_done", "finish_reason": "tool_calls", "tool_calls": [{
            "id": f"call_{n}", "name": "list_changed_files", "arguments": "{}"}]}
        return

    if "long answer" in q:
        yield from _words("The retry loop has three issues. First, the")
        yield {"type": "turn_done", "finish_reason": "length", "tool_calls": []}
        return

    if not any(w in q for w in ("pr", "review", "payments", "142", "diff")):
        yield from _words("I can only review pull request 142. Ask me about its changes.")
        yield {"type": "turn_done", "finish_reason": "stop", "tool_calls": []}
        return

    if len(messages) == 2:
        yield {"type": "turn_done", "finish_reason": "tool_calls", "tool_calls": [{
            "id": "call_diff", "name": "read_diff",
            "arguments": json.dumps({"path": "app/payments.py"})}]}
        return

    yield from _words(FAKE_REVIEW)
    yield {"type": "turn_done", "finish_reason": "tool_calls", "tool_calls": [{
        "id": "call_comment", "name": "post_review_comment",
        "arguments": json.dumps(FAKE_COMMENT)}]}


@pytest.fixture(autouse=True)
def fake_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("FEEDBACK_DB_PATH", str(tmp_path / "feedback.db"))
    monkeypatch.setenv("EVAL_SIGNALS_PATH", str(tmp_path / "eval_signals.jsonl"))
    config.get_settings.cache_clear()
    monkeypatch.setattr("app.main.stream_turn", _fake_stream_turn)
    # Enter the lifespan so init_db() runs on boot against THIS test's tmp_path.
    with TestClient(app):
        yield
    config.get_settings.cache_clear()
