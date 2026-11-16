"""Idempotency, durability, and the result backend - the job-body guarantees.

These are the tests that pin the two claims a background job must be able to make:
running it twice is safe, and the answer survives the process that produced it.
"""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import config, jobs, tasks
from app.jobs import SQLiteJobStore
from app.main import app

client = TestClient(app)


def test_ingest_is_idempotent():
    """The second run indexes nothing new - retries are safe by construction."""
    store = jobs.get_store()
    store.create("jobA", "ingest", {})
    store.create("jobB", "ingest", {})

    first = tasks.run_ingest("jobA", "runbooks", 4, step_delay=0)
    second = tasks.run_ingest("jobB", "runbooks", 4, step_delay=0)

    assert first["newly_indexed"] == 4
    assert second["newly_indexed"] == 0
    assert store.counts()["indexed_documents"] == 4     # not 8


def test_a_blind_insert_double_ingests(monkeypatch):
    """IDEMPOTENT_INGEST=false - the failure this pattern exists to prevent.

    Nothing raises. Nothing is logged as an error. The corpus is simply in the index
    twice, and retrieval starts returning the same chunk more than once.
    """
    monkeypatch.setenv("IDEMPOTENT_INGEST", "false")
    config.get_settings.cache_clear()

    store = jobs.get_store()
    store.create("jobA", "ingest", {})
    store.create("jobB", "ingest", {})
    tasks.run_ingest("jobA", "runbooks", 4, step_delay=0)
    tasks.run_ingest("jobB", "runbooks", 4, step_delay=0)

    assert store.counts()["indexed_documents"] == 8      # double-ingested


def test_idempotency_survives_a_restart(tmp_path: Path, monkeypatch):
    """The upsert lives in the result backend, so a redeploy does not re-index the world.

    With an in-process dict instead, every restart silently re-ingests everything -
    which is expensive, slow, and invisible until someone reads the bill.
    """
    db = tmp_path / "restart.db"
    store = SQLiteJobStore(db)
    monkeypatch.setattr(tasks, "get_store", lambda: store)
    store.create("job1", "ingest", {})
    assert tasks.run_ingest("job1", "runbooks", 4, step_delay=0)["newly_indexed"] == 4

    # Process restart: a brand-new store object over the same file.
    reopened = SQLiteJobStore(db)
    monkeypatch.setattr(tasks, "get_store", lambda: reopened)
    reopened.create("job2", "ingest", {})
    assert tasks.run_ingest("job2", "runbooks", 4, step_delay=0)["newly_indexed"] == 0
    # And the finished job from before the "restart" is still readable.
    assert reopened.get("job1")["state"] == "done"


def test_a_failing_job_records_why_before_it_raises():
    """A worker that blows up says what happened - and leaves the STATE to the queue.

    The body writes the error and re-raises; whether that failure means "retrying"
    or "dead_letter" depends on how many attempts are left, which only the queue
    knows. See tests/test_queue.py for both outcomes.
    """
    store = jobs.get_store()
    store.create("boom", "ingest", {})
    with pytest.raises(ValueError):
        tasks.run_ingest("boom", "corrupt-pdfs", 5, step_delay=0)

    job = store.get("boom")
    assert "malformed PDF header" in job["error"]
    assert job["state"] == "started"      # not a terminal state - the queue decides


def test_no_result_backend_loses_the_result(monkeypatch):
    """RESULT_BACKEND=none - producer + worker with nowhere to write is fire-and-forget.

    The job genuinely runs. The client polls "queued, 0%" forever, because nothing
    wrote the outcome down.
    """
    monkeypatch.setenv("RESULT_BACKEND", "none")
    config.get_settings.cache_clear()
    jobs.get_store.cache_clear()

    job_id = client.post("/ingest", json={"corpus": "runbooks", "documents": 2}).json()["job_id"]
    result = tasks.run_ingest(job_id, "runbooks", 2, step_delay=0)
    assert result["documents"] == 2                      # the work really happened

    status = client.get(f"/jobs/{job_id}").json()        # ...and left no trace
    assert status["state"] == "queued"
    assert status["progress"] == 0
    assert status["result"] is None


def test_unknown_job_kind_is_not_silent():
    with pytest.raises(KeyError):
        tasks.run_job("summarise-everything", "job1", {})
