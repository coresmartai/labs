"""The producer side - enqueue a job, return immediately, let a worker drain it.

    producer (POST /ingest) -> QUEUE -> worker -> result backend -> GET /jobs/{id}
                                ^^^^^

Two interchangeable backends sit behind one ``enqueue`` call:

``local``  (default)  a real ``queue.Queue`` drained by worker THREADS in this
                      process. No broker, no Redis, no Docker - so the producer /
                      worker split, the retry policy, the backoff and the
                      dead-letter queue are all real and observable with nothing
                      but ``pip install``.

``celery``            real Celery tasks on a Redis broker, drained by a SEPARATE
                      worker process started from the same code:
                      ``celery -A app.celery_app worker --loglevel=info``.

What the local backend genuinely cannot give you - and what the broker is for -
is a queue that survives *this* process dying, work spread across machines, and
acknowledgement semantics (ack/nack, redelivery on worker crash, visibility
timeouts). Nothing above the seam changes when you switch; that is the point of
having a seam.

RETRY POLICY - ``JOB_MAX_RETRIES`` applies to both backends; the backoff does not:
  * local:  one attempt + up to JOB_MAX_RETRIES, backoff RETRY_BACKOFF_SECONDS*2**(n-1),
  * celery: the same retry count, but Celery's own retry_backoff (1s base) plus jitter,
  * then the job is **dead-lettered**, not retried forever. A poison message - a
    corrupt document that fails identically every time - must stop consuming
    workers and money and wait for a human.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from functools import lru_cache
from typing import Any, Protocol

from app.config import get_settings
from app.jobs import get_store
from app.tasks import run_job

logger = logging.getLogger(__name__)


def new_job_id() -> str:
    return uuid.uuid4().hex[:12]


class JobQueue(Protocol):
    name: str

    def enqueue(self, kind: str, job_id: str, payload: dict[str, Any]) -> None: ...
    def depth(self) -> int: ...
    def workers(self) -> int: ...


# ── Local backend: worker threads, no broker ─────────────────────────────────

class LocalQueue:
    """A real queue drained by worker threads. Retries, backs off, dead-letters."""

    name = "local"

    def __init__(self, concurrency: int, max_retries: int, backoff: float) -> None:
        self._q: queue.Queue[tuple[str, str, dict[str, Any], int]] = queue.Queue()
        self._concurrency = max(1, concurrency)
        self._max_retries = max_retries
        self._backoff = backoff
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()

    def _ensure_workers(self) -> None:
        """Start the worker pool on first use - not at import time, so `pytest` and
        `--reload` do not spawn threads for a process that never enqueues anything."""
        with self._lock:
            if self._threads:
                return
            for i in range(self._concurrency):
                t = threading.Thread(target=self._drain, name=f"worker-{i}", daemon=True)
                t.start()
                self._threads.append(t)
            logger.info("local queue: %d worker thread(s) started", self._concurrency)

    def enqueue(self, kind: str, job_id: str, payload: dict[str, Any]) -> None:
        self._ensure_workers()
        self._q.put((kind, job_id, payload, 1))

    def _drain(self) -> None:
        while True:
            kind, job_id, payload, attempt = self._q.get()
            try:
                self._run_once(kind, job_id, payload, attempt)
            except Exception:                     # a worker thread must never die
                logger.exception("worker loop error on job_id=%s", job_id)
            finally:
                self._q.task_done()

    def _run_once(self, kind: str, job_id: str, payload: dict[str, Any], attempt: int) -> None:
        store = get_store()
        store.update(job_id, attempts=attempt)
        try:
            run_job(kind, job_id, payload)
            return
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        if attempt <= self._max_retries:
            wait = self._backoff * (2 ** (attempt - 1))
            logger.warning(
                "job_id=%s failed (attempt %d/%d) - retrying in %.2fs: %s",
                job_id, attempt, self._max_retries, wait, error,
            )
            # Mark retrying BEFORE the wait, not after: a poller on a 200ms tick has to
            # be able to SEE this state while the backoff is happening. Setting it after
            # the sleep leaves a sub-millisecond window nobody can observe.
            store.update(job_id, state="retrying", progress=0)
            time.sleep(wait)
            self._q.put((kind, job_id, payload, attempt + 1))
            return

        logger.error("job_id=%s dead-lettered after %d attempts: %s", job_id, attempt, error)
        store.update(job_id, state="dead_letter", error=error)

    def depth(self) -> int:
        return self._q.qsize()

    def workers(self) -> int:
        return len(self._threads)


# ── Celery backend: Redis broker, separate worker process ────────────────────

#: Reported by depth()/workers() when the broker itself could not be reached, so a
#: dashboard can say "unknown" instead of quietly showing a healthy-looking zero.
_UNREACHABLE = -1
#: How long a broadcast ping waits for replies, and how long its answer is reused.
#: The cache is long because the ping is expensive (seconds against a remote broker)
#: and a worker count is a number you read, not one you alarm on per-event.
_PING_TIMEOUT = 1.0
_WORKER_CACHE_SECONDS = 30.0
#: How long a caller will wait for someone else's in-flight ping before giving up.
_PING_WAIT_SECONDS = 15.0

class CeleryQueue:
    """Enqueues onto Redis; a `celery worker` process runs the same task bodies."""

    name = "celery"

    def __init__(self) -> None:
        from app.celery_app import celery_app, run_job_task  # noqa: PLC0415

        self._app = celery_app
        self._task = run_job_task
        self._workers_cached = _UNREACHABLE    # -1 = not yet known, not "zero workers"
        self._workers_checked_at = -_WORKER_CACHE_SECONDS   # force a real ping first time
        self._ping_lock = threading.Lock()
        self._redis: Any = None
        # The first ping costs seconds (a broadcast to a remote broker). Pay it in the
        # background at startup so the first /queue/stats a UI polls is already warm.
        threading.Thread(target=self.workers, name="warm-worker-count", daemon=True).start()

    def _broker(self) -> Any:
        """One reused Redis connection for reads. Opening a fresh one per call costs
        a TCP+TLS+AUTH round trip - against a hosted broker that is seconds, on a
        route the UI polls. Cleared on error so the next read reconnects."""
        if self._redis is None:
            self._redis = self._app.connection_for_read().default_channel.client
        return self._redis

    def enqueue(self, kind: str, job_id: str, payload: dict[str, Any]) -> None:
        self._task.apply_async(args=[kind, job_id, payload])

    def depth(self) -> int:
        """Queue depth = the length of the broker list. The number you alarm on.

        Returns -1, not 0, when the broker cannot be reached. 0 means "empty
        queue"; a depth alarm that cannot tell those apart goes silent at exactly
        the moment the broker dies, which is when you most need it to fire.
        """
        try:
            return self._broker().llen("celery")
        except Exception:
            logger.warning("could not read queue depth from the broker", exc_info=True)
            self._redis = None                     # force a reconnect on the next read
            return _UNREACHABLE

    def workers(self) -> int:
        """Live workers, counted by a broadcast ping - cached for 30 s.

        Two things make the naive call unusable behind /queue/stats, which a UI
        polls: `inspect()` with no timeout waits out its full reply window, and
        each call opens a fresh broker connection. Against a remote broker that is
        ~10 s per poll. An explicit timeout plus a short cache makes it ~0 s on the
        hot path, at the cost of a worker count that can be a few seconds stale -
        the right trade for a number you read, not one you alarm on per-event.
        """
        if time.monotonic() - self._workers_checked_at < _WORKER_CACHE_SECONDS:
            return self._workers_cached
        # WAIT for an in-flight ping rather than returning the cold -1. Callers must
        # never see "unknown" just because they asked early: -1 has to mean "the
        # broker did not answer", or a reader cannot tell a start-up race from a
        # genuine outage. The startup warm-up makes this wait rare.
        if not self._ping_lock.acquire(timeout=_PING_WAIT_SECONDS):
            return self._workers_cached        # genuinely contended - last known value
        try:
            if time.monotonic() - self._workers_checked_at < _WORKER_CACHE_SECONDS:
                return self._workers_cached    # another thread refreshed it while we waited
            try:
                n = len(self._app.control.inspect(timeout=_PING_TIMEOUT).ping() or {})
            except Exception:
                logger.warning("could not ping workers over the broker", exc_info=True)
                n = _UNREACHABLE
            self._workers_cached, self._workers_checked_at = n, time.monotonic()
            return n
        finally:
            self._ping_lock.release()


@lru_cache(maxsize=1)
def get_queue() -> JobQueue:
    s = get_settings()
    if s.queue_backend == "celery":
        logger.info("queue backend: celery on %s", s.redis_url_safe)
        return CeleryQueue()
    return LocalQueue(s.worker_concurrency, s.job_max_retries, s.retry_backoff_seconds)


def submit(kind: str, payload: dict[str, Any]) -> str:
    """Create the job row, hand it to the queue, return the ticket. Milliseconds.

    INGEST_INLINE=true is the failure demo: the work runs HERE, in the request
    handler, and the caller waits for the whole corpus. That is the thirty-second
    rule being violated - the same code, in the wrong place.
    """
    s = get_settings()
    job_id = new_job_id()
    get_store().create(job_id, kind, payload)

    if s.ingest_inline:
        logger.warning("INGEST_INLINE=true - running %s in the request handler", kind)
        get_store().update(job_id, attempts=1)
        try:
            run_job(kind, job_id, payload)
        except Exception:                          # no queue here, so no retry: failed
            get_store().update(job_id, state="failed")
            logger.exception("inline %s failed", kind)
        return job_id

    get_queue().enqueue(kind, job_id, payload)
    return job_id


def get_job(job_id: str) -> dict[str, Any] | None:
    return get_store().get(job_id)
