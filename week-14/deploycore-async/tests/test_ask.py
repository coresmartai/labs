"""The /ask answer path - metrics, the cost-and-quality trace, and provenance.

The OpenTelemetry spans are real, but the model call underneath is stubbed (see
tests/conftest.py), so these run offline and deterministically. The tests pin the
*contract* - the span tree, the provenance, the metric types and the scores the stub
produces. For a genuine completion see `tests_live/` (`pytest tests_live -q`, needs a
real key).
"""
from fastapi.testclient import TestClient

from app.main import app
from app.scoring import score_groundedness

client = TestClient(app)

# A representative grounded answer, used to pin the pure scorer without a model call.
_GROUNDED = (
    "billing-api is failing readiness because /var/log/billing filled the disk [1]. "
    "Clear the rotated logs, then restart; if it refills within an hour, inspect "
    "logrotate [2]."
)
_CITATIONS = [
    {"marker": "[1]", "source": "runbook/billing-api.md#disk-full"},
    {"marker": "[2]", "source": "runbook/logrotate.md#recurring"},
]


def test_ask_returns_metrics_and_trace():
    r = client.post("/ask", json={"question": "billing-api readiness is failing", "user_id": "u-42"})
    assert r.status_code == 200
    body = r.json()
    # The provenance + cost/quality metrics the trace and dashboards need.
    assert body["model"] == "gpt-5.4-mini-2026-03-17"
    assert body["prompt_version"] == "answer-v4"
    assert body["cost_usd"] > 0                 # real tokens -> a real, positive cost
    assert body["groundedness"] >= 0.75  # >=0.75: falsifiable (scorer floor is 0.0), unlike the old 0..1 range
    assert isinstance(body["citations"], list)
    # The span tree, in completion order (root last) - built by our code, so exact.
    span_names = [s["name"] for s in body["trace"]]
    assert span_names == ["retrieve_context", "llm.chat", "score_groundedness", "ask"]
    llm_span = next(s for s in body["trace"] if s["name"] == "llm.chat")
    assert llm_span["attributes"]["gen_ai.request.model"] == "gpt-5.4-mini-2026-03-17"
    assert "cost_usd" in llm_span["attributes"]


def test_ask_empty_question_rejected():
    assert client.post("/ask", json={"question": "   "}).status_code == 422


def test_version_triple():
    body = client.get("/version").json()
    assert set(body) == {"prompt_version", "model", "git_sha"}
    assert body["prompt_version"] == "answer-v4"
    assert body["model"] == "gpt-5.4-mini-2026-03-17"


def test_groundedness_reads_the_answer_text():
    """The score is a function of the TEXT, not of how many citation objects we hold."""
    assert score_groundedness(_GROUNDED, _CITATIONS) == 0.95
    assert score_groundedness("no markers here.", _CITATIONS) == 0.0
    assert score_groundedness(_GROUNDED, []) == 0.0
