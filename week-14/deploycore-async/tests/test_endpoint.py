"""Route smoke + contract tests - the 202/poll contract, and nothing over the wire."""
import time

import re

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def poll(job_id: str, until: tuple[str, ...] = ("done", "failed", "dead_letter"), tries: int = 400) -> dict:
    """Poll GET /jobs/{id} the way the browser UI does."""
    status: dict = {}
    for _ in range(tries):
        status = client.get(f"/jobs/{job_id}").json()
        if status["state"] in until:
            return status
        time.sleep(0.02)
    return status


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model"] == "gpt-5.4-mini-2026-03-17"
    assert body["queue_backend"] == "local"


def test_ingest_returns_202_with_a_ticket_not_a_result():
    r = client.post("/ingest", json={"corpus": "runbooks", "documents": 5})
    assert r.status_code == 202
    body = r.json()
    assert body["kind"] == "ingest"
    assert body["poll"] == f"/jobs/{body['job_id']}"
    # A ticket, not a result: the corpus is nowhere in this response.
    assert "newly_indexed" not in body

    done = poll(body["job_id"])
    assert done["state"] == "done"
    assert done["progress"] == 100
    assert done["result"]["documents"] == 5
    assert done["result"]["newly_indexed"] == 5


def test_the_handler_returns_before_the_work_finishes():
    """The whole point of the 202: the request is back long before the job is."""
    t0 = time.perf_counter()
    r = client.post("/ingest", json={"corpus": "big", "documents": 40})
    handler_ms = (time.perf_counter() - t0) * 1000
    assert r.status_code == 202

    in_flight = client.get(f"/jobs/{r.json()['job_id']}").json()
    assert in_flight["state"] in ("queued", "started")
    assert in_flight["progress"] < 100
    # 40 documents at a 10 ms step is ~400 ms of work; the handler took a fraction.
    assert handler_ms < 200


def test_batch_eval_uses_the_same_queue():
    r = client.post("/batch-eval", json={"sample": 3})
    assert r.status_code == 202
    assert r.json()["kind"] == "batch_eval"
    done = poll(r.json()["job_id"])
    assert done["state"] == "done"
    assert done["result"]["sampled"] == 3
    assert done["result"]["mean_score"] >= 0.75  # >=0.75: falsifiable (scorer floor is 0.0), unlike the old 0..1 range


def test_unknown_job_404():
    assert client.get("/jobs/nonexistent").status_code == 404


def test_invalid_ingest_request_is_rejected_before_enqueue():
    assert client.post("/ingest", json={"corpus": "", "documents": 5}).status_code == 422
    assert client.post("/ingest", json={"corpus": "runbooks", "documents": 0}).status_code == 422


def test_queue_stats_reports_depth_and_dead_letters():
    job_id = client.post("/ingest", json={"corpus": "runbooks", "documents": 3}).json()["job_id"]
    poll(job_id)
    stats = client.get("/queue/stats").json()
    assert stats["backend"] == "local"
    assert stats["workers"] >= 1
    assert stats["done"] >= 1
    assert stats["dead_letter"] == 0
    assert stats["indexed_documents"] == 3
    assert client.get("/queue/dead-letters").json() == []


def test_readme_and_ui_are_served():
    """200 is not enough: a README that embeds an image nobody serves renders broken."""
    readme = client.get("/readme")
    assert readme.status_code == 200
    assert client.get("/").status_code == 200
    embedded = re.findall(r'<img [^>]*src="([^"]+)"', readme.text)
    assert embedded, "the README should still embed its screenshots"
    for src in embedded:
        assert client.get(f"/{src}").status_code == 200, f"broken embed: {src}"
    assert client.get("/nope.png").status_code == 404
