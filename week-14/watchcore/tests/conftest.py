"""Test fixtures - no broker, no Redis, no network, and a deterministic model.

One thing is stubbed here, and only one: the OpenAI client inside ``app.llm``.

**The queue is not.** ``QUEUE_BACKEND=local`` is a real producer/worker split: real
threads, real retries, real exponential backoff, a real dead-letter path and a real
SQLite result backend. Every test in here exercises the shipped queue code. Each test
gets its own SQLite file in a temp directory and a near-zero backoff so the retry paths
run in milliseconds.

**The chat model is.** ``/ask`` calls the live chat model, so without a stub this suite
would need a funded key, cost money on every run, and return different text each time.
None of that is what these tests are about - they assert on job state, attempt counts,
dead-lettering, idempotency and span shape. Everything above that one seam stays real,
including the price table and the trace.

The embedder needs no stub: ``embed_batch`` already ships stubbed (see app/llm.py), so
``run_ingest`` never leaves the process. The fixture only pins its fake latency to 0.

Tests that genuinely want a live call live in ``tests_live/`` and are not collected by
default. See ``pytest.ini``.
"""
import os
from types import SimpleNamespace

import pytest

# Set BEFORE the test modules import app.main. `setup_tracing()` runs at import and
# latches the provider permanently, so a fixture-time pin would be too late - and the
# README tells the learner to set OTEL_EXPORTER=otlp for the Jaeger walkthrough, which
# would otherwise turn this suite red on a correct app. Hard-set, not setdefault: the
# point is that the suite ignores the developer's .env.
os.environ["OTEL_EXPORTER"] = "console"

from app import config, jobs, llm, metrics, pricing, queue  # noqa: E402

#: A canned reply citing [1] and [2], so `_citations_in` finds two citations and the
#: `score_groundedness` span has something real to score.
_REPLY = (
    "Clear the rotated logs in /var/log/billing to reclaim disk space, then restart "
    "the service [1]. If the disk refills within the hour, fix the logrotate "
    "configuration [2]."
)


class _FakeEmbeddings:
    # UNREACHABLE while EMBEDDER_IS_STUBBED is True: `embed_batch` returns fake vectors
    # without constructing a client, so nothing calls this. Kept deliberately - uncomment
    # the real call in app/llm.py and this is what keeps the suite offline and free.
    def create(self, model, input, **kwargs):
        # Deterministic, cheap, and the right shape: one vector per input chunk.
        # Components stay inside [-1, 1] like a real embedding.
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[(len(text) % 10) / 10.0, 0.5, -0.25])
                  for text in input]
        )


class _FakeCompletions:
    def create(self, **kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=_REPLY),
                finish_reason="stop",
            )],
            usage=SimpleNamespace(
                prompt_tokens=180,
                completion_tokens=40,
                prompt_tokens_details=SimpleNamespace(cached_tokens=0),
            ),
        )


class _FakeClient:
    def __init__(self, *args, **kwargs):
        self.embeddings = _FakeEmbeddings()
        self.chat = SimpleNamespace(completions=_FakeCompletions())

    # The real OpenAI client is a context manager (see app/llm.py); the stub must
    # mirror that contract or `with OpenAI(...)` raises AttributeError under test.
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture(autouse=True)
def fake_settings(monkeypatch, tmp_path, request):
    monkeypatch.setenv("OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY", "test-key"))
    monkeypatch.setenv("QUEUE_BACKEND", "local")
    monkeypatch.setenv("RESULT_BACKEND", "sqlite")
    monkeypatch.setenv("JOB_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("INGEST_STEP_DELAY", "0.01")
    monkeypatch.setenv("EMBED_STUB_LATENCY_SECONDS", "0")   # no fake latency under test
    monkeypatch.setenv("RETRY_BACKOFF_SECONDS", "0.01")
    # Pinned so the suite ignores the developer's .env. The notebook's §7/§8 tell the
    # learner to flip the two toggles below in .env; without these pins, forgetting to
    # put them back turns a correct build red.
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5.4-mini-2026-03-17")
    monkeypatch.setenv("IDEMPOTENT_INGEST", "true")
    monkeypatch.setenv("INGEST_INLINE", "false")
    # Asserted by test_ask.py and test_otel.py; a developer with another version in
    # .env would otherwise get red tests on a correct app.
    monkeypatch.setenv("PROMPT_VERSION", "answer-v4")
    # Project 28 settings, pinned for the same reason.
    monkeypatch.setenv("EVAL_THRESHOLD", "0.80")
    monkeypatch.setenv("PRICE_TABLE_VERSION", "prices-2026-11")
    monkeypatch.setenv("ALERTS_DB_PATH", str(tmp_path / "alerts.db"))
    monkeypatch.setenv("DRIFT_CONSECUTIVE_RUNS", "2")
    monkeypatch.setenv("MAX_ATTR_CHARS", "64")
    monkeypatch.delenv("LATENCY_BUCKETS_MS", raising=False)
    if "live" not in request.keywords:
        monkeypatch.setattr(llm, "OpenAI", _FakeClient)
    _clear()
    yield
    _clear()


def _clear() -> None:
    # Let a worker thread finish the job it's mid-processing - including a retry's
    # backoff sleep - before the store beneath it is closed. LocalQueue's threads
    # are real and outlive a single test; without this join, a straggler thread
    # calls store.update() right after close() below and dies with
    # "sqlite3.ProgrammingError: Cannot operate on a closed database".
    try:
        pending = getattr(queue.get_queue(), "_q", None)
        if pending is not None:
            pending.join()
    except Exception:
        pass
    # Close before dropping the cache, or every test leaks an open SQLite handle to a
    # tmp_path file (on Windows that also blocks temp cleanup).
    try:
        jobs.get_store().close()
    except Exception:
        pass
    config.get_settings.cache_clear()
    pricing.load_price_table.cache_clear()
    metrics.reset_latency_histogram()
    jobs.get_store.cache_clear()
    queue.get_queue.cache_clear()
