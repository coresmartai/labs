"""The queue seam - and the simplification it hides.

DELIBERATE SIMPLIFICATION: the "queue" behind `POST /webhook/alert` is an in-memory Python
list. It is reachable ONLY through `enqueue()` and `fetch()`, so a real broker - SQS, Redis
Streams, RabbitMQ, Kafka - drops in behind those two functions without the handler changing a
line. That is the point of a seam: the shape of the call site is the production shape even
when the thing behind it is a list.

WHAT YOU DO NOT GET: **redelivery.** A real broker holds an un-acked message and re-delivers
it if the worker dies mid-job. This list cannot: if the process dies mid-diagnosis, the queue
loses the job and nothing redelivers it. The action row survives in `app/store.py`, still
`accepted`, and startup recovery (`sre.recover_interrupted`) re-queues it - recovery on
restart, not redelivery. Redelivery while the process keeps running is a production practice
we describe, not code we ship - and the README says so out loud.

This module is the TRANSPORT and nothing else - it moves a job, it never owns state. The state
is a row in `app/store.py`, which is why the paused action survives a restart even though the
in-flight job does not.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# The transport, not the state. The state lives in store.py.
_QUEUE: list[dict] = []


def enqueue(job: dict) -> None:
    """Hand a job to the queue. In production: `broker.publish(...)`."""
    _QUEUE.append(job)
    logger.info("enqueued job for action %s (depth=%d)", job.get("action_id"), len(_QUEUE))


def fetch() -> dict | None:
    """Take the next job, FIFO. In production: `broker.receive(...)` with an ack."""
    try:
        return _QUEUE.pop(0)                # one atomic step - two workers never get one job
    except IndexError:
        return None


def depth() -> int:
    """Test/ops helper - how many jobs are waiting."""
    return len(_QUEUE)


def reset() -> None:
    """Test helper - drop every queued job."""
    _QUEUE.clear()
