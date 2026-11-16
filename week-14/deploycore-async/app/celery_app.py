"""The production path: real Celery tasks on a Redis broker.

Nothing in this file is needed to run the package - ``QUEUE_BACKEND=local`` is the
default and needs no broker at all. This is here because "Celery with Redis" is the
shape you will meet in production, and the interesting part is how *little* of it
is code: a broker URL, a result backend URL, a retry policy, and one task that
delegates straight to the same function bodies in ``app/tasks.py``.

Run it (needs a Redis on ``REDIS_URL``; no Docker required if Redis is installed
natively, and Memurai or WSL both work on Windows):

    # 1. terminal one - the API (producer)
    set QUEUE_BACKEND=celery
    uvicorn app.main:app --reload

    # 2. terminal two - the worker (consumer). SAME code, different command.
    celery -A app.celery_app worker --loglevel=info
    celery -A app.celery_app worker --loglevel=info --pool=solo   # Windows

    # 3. optional - Flower, the Celery monitoring UI, on http://localhost:5555
    celery -A app.celery_app flower      # needs `pip install flower` - not a dependency

That "same code, different command" is the deployment punchline: in a container
world the worker is the *same image* as the API, started with `celery worker`
instead of `uvicorn`. You scale the two independently because they share nothing
but the broker.

Settings worth understanding rather than copying:

``acks_late=True``            acknowledge a message only after the task finishes, so
                              a worker that dies mid-job gets its message redelivered
                              instead of losing the work. It is why idempotency is
                              mandatory: redelivery means re-running.
``task_reject_on_worker_lost`` the same guarantee when the process is killed outright.
``max_retries`` + ``retry_backoff``  bounded retries with exponential backoff, then
                              the task gives up - and ``on_failure`` writes it to the
                              dead-letter state instead of retrying it forever.
``worker_prefetch_multiplier=1``  do not let one worker hoard a batch of long jobs
                              while another sits idle. Correct for slow AI tasks;
                              wrong for thousands of millisecond-long ones.
"""
from __future__ import annotations

import logging

from celery import Celery, Task

from app.config import get_settings
from app.jobs import get_store
from app.tasks import run_job

logger = logging.getLogger(__name__)

_settings = get_settings()

celery_app = Celery(
    "deploycore",
    broker=_settings.redis_url,
    backend=_settings.redis_url,      # Redis is the result backend too, in production
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    result_expires=3600,
    # The nightly eval - the loop that watches the loop - as a scheduled job.
    # Run it with: celery -A app.celery_app beat --loglevel=info
    beat_schedule={
        "nightly-batch-eval": {
            "task": "deploycore.run_job",
            "schedule": 24 * 60 * 60.0,
            "kwargs": {"kind": "batch_eval", "job_id": "nightly", "payload": {"sample": 5}},
        },
    },
)


class JobTask(Task):
    """Base task that dead-letters instead of dying quietly."""

    def on_failure(self, exc, task_id, args, kwargs, einfo) -> None:  # noqa: ANN001
        """Called once retries are exhausted - the poison-message exit."""
        job_id = (args[1] if len(args) > 1 else kwargs.get("job_id")) or task_id
        get_store().update(job_id, state="dead_letter", error=f"{type(exc).__name__}: {exc}")
        logger.error("job_id=%s dead-lettered by celery: %s", job_id, exc)


@celery_app.task(
    name="deploycore.run_job",
    base=JobTask,
    bind=True,
    autoretry_for=(Exception,),
    retry_backoff=True,          # exponential: 1s, 2s, 4s …
    retry_jitter=True,           # spread the herd, so retries do not synchronise
    max_retries=_settings.job_max_retries,
)
def run_job_task(self, kind: str, job_id: str, payload: dict) -> dict:
    """Celery's entry point. The work itself is `app/tasks.py` - unchanged."""
    store = get_store()
    # Beat schedules call this task directly, bypassing queue.submit() - so the row
    # may not exist yet. Without it every update() below is a silent no-op and the
    # nightly eval would never be observable in /jobs or /queue/dead-letters.
    if store.get(job_id) is None:
        store.create(job_id, kind, payload)
    store.update(job_id, attempts=self.request.retries + 1)
    return run_job(kind, job_id, payload)
