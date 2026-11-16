"""Test fixtures - stub settings and the live LLM call so tests need no real
API key and never touch the network.

We set env vars (pydantic-settings reads os.environ) and clear the settings
cache, so every module's `get_settings()` picks up the test values regardless
of import binding. The app always calls the real OpenAI SDK in production;
`stream_turn` is monkeypatched here to a deterministic fake generator so
tests stay fast, offline, and reproducible. Everything downstream of the
mocked model call - `search_runbook`, `restart_service`, `execute_tool` -
still runs for real, so tests exercise the actual tool logic, not a canned
double. The feedback DB and eval-signals file are redirected into a tmp dir
so tests never touch a real database.
"""
import json
import os
import re

# `app.main` reads get_settings().log_level at import time (module-level
# logging.basicConfig call), and openai_api_key has no default - so the key
# must be in the environment before any test module imports app.main. A
# monkeypatch inside a fixture runs too late; conftest.py's own module body
# runs first, during collection, which is early enough.
os.environ.setdefault("OPENAI_API_KEY", "test-key")

import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app

# A fixed answer so tests can assert on its citation markers deterministically.
# The [n] markers line up with the citations app/main.py builds from the real
# search_runbook hits for the fake's "billing-api disk full readiness" query:
# [1] is billing-api.md, [2] is logrotate.md. The restart proposed below is what
# drives the approval gate in the tests - it is the fixture's job, not advice the
# billing-api runbook actually gives.
_FAKE_ANSWER = (
    "The billing-api service is failing readiness checks because its disk is "
    "full [1]. The runbook's first remediation step is to clear the rotated log "
    "archive under /var/log/billing, which typically reclaims enough space to "
    "pass the check [1]. If the disk fills again within an hour, that points at "
    "a log-rotation misconfiguration rather than a one-off spike [2]. I can "
    "restart the service once space is reclaimed, but that is a side-effecting "
    "action, so it needs your approval before it runs."
)


def _fake_stream_turn(messages, tools):
    """Deterministic stand-in for app.llm.stream_turn - no network, no key.

    Mirrors real model-driven behaviour instead of a single scripted path: an
    unrelated question gets a plain zero-tool-call answer; a billing-api
    question drives the same search-then-answer-then-propose-restart turns
    the trust layer is built to display. `messages` length tells us which
    turn we're on - 2 (system + user) is the first call, longer means the
    tool result from the previous turn is already appended.
    """
    question = messages[1]["content"]
    is_billing = any(w in question.lower() for w in ("billing-api", "disk", "readiness"))

    if not is_billing:
        for chunk in re.findall(r"\S+\s*", "That doesn't match anything in the runbook corpus."):
            yield {"type": "content", "delta": chunk}
        yield {"type": "turn_done", "finish_reason": "stop", "tool_calls": []}
        return

    if len(messages) == 2:
        yield {
            "type": "turn_done",
            "finish_reason": "tool_calls",
            "tool_calls": [{
                "id": "call_search",
                "name": "search_runbook",
                "arguments": json.dumps({"query": "billing-api disk full readiness", "service": "billing-api"}),
            }],
        }
        return

    for chunk in re.findall(r"\S+\s*", _FAKE_ANSWER):
        yield {"type": "content", "delta": chunk}
    yield {
        "type": "turn_done",
        "finish_reason": "tool_calls",
        "tool_calls": [{
            "id": "call_restart",
            "name": "restart_service",
            "arguments": json.dumps({"service": "billing-api"}),
        }],
    }


@pytest.fixture(autouse=True)
def fake_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("FEEDBACK_DB_PATH", str(tmp_path / "feedback.db"))
    monkeypatch.setenv("EVAL_SIGNALS_PATH", str(tmp_path / "eval_signals.jsonl"))
    config.get_settings.cache_clear()
    monkeypatch.setattr("app.main.stream_turn", _fake_stream_turn)
    # Enter the app's lifespan so init_db() really runs on boot - against THIS
    # test's tmp_path. Without this the feedback tests would have to create the
    # table by hand, and the boot wiring the video's second failure mode removes
    # would be untested.
    with TestClient(app):
        yield
    config.get_settings.cache_clear()
