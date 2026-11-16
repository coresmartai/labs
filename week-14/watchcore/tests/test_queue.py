"""Retry, backoff, dead-lettering, and the blocking-handler failure demo."""
import time

from fastapi.testclient import TestClient

from app import config, jobs, queue
from app.main import app
from tests.test_endpoint import poll

client = TestClient(app)


def test_a_transient_failure_is_retried_and_then_succeeds():
    """`flaky-*` dies halfway through attempt 1. Attempt 2 finishes the job."""
    job_id = client.post("/ingest", json={"corpus": "flaky-corpus", "documents": 6}).json()["job_id"]
    done = poll(job_id)

    assert done["state"] == "done"
    assert done["attempts"] == 2                     # retried exactly once
    assert done["result"]["documents"] == 6
    # Idempotency did its job: the half-corpus from attempt 1 was not indexed twice.
    assert jobs.get_store().counts()["indexed_documents"] == 6


def test_a_retry_without_idempotency_double_ingests(monkeypatch):
    """Same transient failure, IDEMPOTENT_INGEST=false: the retry duplicates work."""
    monkeypatch.setenv("IDEMPOTENT_INGEST", "false")
    config.get_settings.cache_clear()

    job_id = client.post("/ingest", json={"corpus": "flaky-corpus", "documents": 6}).json()["job_id"]
    done = poll(job_id)

    assert done["state"] == "done"
    # 3 documents indexed before the crash, then all 6 again on the retry.
    assert jobs.get_store().counts()["indexed_documents"] > 6


def test_a_poison_message_is_dead_lettered_not_retried_forever():
    """`corrupt-*` fails identically every attempt. Bounded retries, then a human."""
    max_retries = config.get_settings().job_max_retries
    job_id = client.post("/ingest", json={"corpus": "corrupt-pdfs", "documents": 5}).json()["job_id"]
    dead = poll(job_id)

    assert dead["state"] == "dead_letter"
    assert dead["attempts"] == max_retries + 1        # the first try plus its retries
    assert "malformed PDF header" in dead["error"]

    listed = client.get("/queue/dead-letters").json()
    assert [d["job_id"] for d in listed] == [job_id]
    assert client.get("/queue/stats").json()["dead_letter"] == 1


def test_retries_back_off_instead_of_hammering(monkeypatch):
    """The waits between attempts double: base, 2x base, 4x base.

    Driven through LocalQueue._run_once directly and recorded from the queue's own
    sleep. A wall-clock assertion does not work here: elapsed time is dominated by
    INGEST_STEP_DELAY across four attempts, so it passes with the backoff deleted.
    """
    # INGEST_STEP_DELAY -> 0 so the only non-zero sleeps recorded are the backoff's
    # (app.queue.time and app.tasks.time are the same module object).
    monkeypatch.setenv("INGEST_STEP_DELAY", "0")
    config.get_settings.cache_clear()

    waits: list[float] = []
    monkeypatch.setattr(queue.time, "sleep", lambda s: waits.append(s))

    base = config.get_settings().retry_backoff_seconds
    q = queue.LocalQueue(1, config.get_settings().job_max_retries, base)
    payload = {"corpus": "corrupt-pdfs", "documents": 5}   # corrupt-* fails on doc index 2
    jobs.get_store().create("backoff-probe", "ingest", payload)

    # corrupt-* fails identically every attempt, so this walks the whole retry budget.
    for attempt in range(1, config.get_settings().job_max_retries + 2):
        q._run_once("ingest", "backoff-probe", payload, attempt)

    backoff = [w for w in waits if w]                 # drop the zeroed per-document sleeps
    assert backoff == [base, base * 2, base * 4], f"backoff sequence was {backoff}"
    assert jobs.get_store().get("backoff-probe")["state"] == "dead_letter"


def test_inline_mode_blocks_the_request_thread(monkeypatch):
    """INGEST_INLINE=true - the thirty-second rule, violated on purpose.

    The handler runs the whole corpus itself, so the 202 only comes back once every
    document is done. In production this is the request that gets killed by the
    gateway at 30 seconds with the work half-finished.
    """
    monkeypatch.setenv("INGEST_INLINE", "true")
    config.get_settings.cache_clear()

    r = client.post("/ingest", json={"corpus": "runbooks", "documents": 4})
    assert r.status_code == 202
    # No polling needed - and that is the symptom, not a feature: the work is
    # already finished because the caller waited for all of it.
    status = client.get(f"/jobs/{r.json()['job_id']}").json()
    assert status["state"] == "done"
    assert status["progress"] == 100


def test_queue_depth_is_observable():
    q = queue.get_queue()
    assert q.name == "local"
    assert q.depth() >= 0
    for _ in range(3):
        client.post("/ingest", json={"corpus": "runbooks", "documents": 2})
    assert q.workers() == config.get_settings().worker_concurrency
