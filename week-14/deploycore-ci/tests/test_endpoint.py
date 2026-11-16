"""Smoke + contract tests for the routes.

The OpenAI client is stubbed here (see tests/conftest.py), so these run offline, free
and identically every time - which is what makes it safe to block a deploy on them.
They pin the *contract*: status, schema, provenance and the deterministic scores the
stub produces. For a genuine call against the pinned model see `tests_live/`
(`pytest tests_live -q`, needs a real key and costs a few cents).
"""
import re

from fastapi.testclient import TestClient

from app.eval import score_groundedness
from app.main import app

client = TestClient(app)

# A representative grounded answer, used to pin the pure scorer without calling the
# model. Two markers, each carried by the sentence that makes its claim.
_GROUNDED = (
    "billing-api is failing readiness because /var/log/billing filled the disk [1]. "
    "Clear the rotated logs, then restart; if it refills within an hour, inspect "
    "logrotate [2]."
)
_CITATIONS = [
    {"marker": "[1]", "source": "runbook/billing-api.md#disk-full"},
    {"marker": "[2]", "source": "runbook/logrotate.md#recurring"},
]


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model"] == "gpt-5.4-mini-2026-03-17"


def test_ask_returns_the_provenance_stamp():
    """Stubbed model: pin the contract and provenance, not the exact wording."""
    r = client.post("/ask", json={"question": "billing-api readiness is failing"})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "gpt-5.4-mini-2026-03-17"
    assert body["prompt_version"] == "answer-v4"
    assert body["groundedness"] >= 0.75  # >=0.75: falsifiable (scorer floor is 0.0), unlike the old 0..1 range
    assert isinstance(body["citations"], list)
    assert body["latency_ms"] >= 1


def test_ask_empty_question_rejected():
    r = client.post("/ask", json={"question": "   "})
    assert r.status_code == 422


def test_eval_route_returns_the_gate_scorecard():
    """The scorecard is well-formed and covers the whole golden set."""
    body = client.get("/eval").json()
    assert body["gate_passed"] is True
    assert body["pass_rate"] == 1.0
    assert body["total"] == len(body["cases"]) == 5
    assert body["threshold"] == 0.80


def test_groundedness_reads_the_answer_text():
    """The score is a function of the TEXT, not of how many citation objects we hold.

    Guard against the tempting shortcut `0.45 + 0.25 * len(citations)`, which scores
    a completely fabricated answer 0.95 as long as two citations are attached.
    """
    assert score_groundedness(_GROUNDED, _CITATIONS) == 0.95
    assert score_groundedness("no markers here.", _CITATIONS) == 0.0
    assert score_groundedness(_GROUNDED, []) == 0.0


def test_readme_and_ui_are_served():
    """200 is not enough: a README that embeds an image nobody serves renders broken."""
    readme = client.get("/readme")
    assert readme.status_code == 200
    assert client.get("/").status_code == 200
    # Every <img src="..."> the rendered README emits must actually resolve.
    embedded = re.findall(r'<img [^>]*src="([^"]+)"', readme.text)
    assert embedded, "the README should still embed its screenshots"
    for src in embedded:
        assert client.get(f"/{src}").status_code == 200, f"broken embed: {src}"
    assert client.get("/nope.png").status_code == 404
