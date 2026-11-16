"""The job bodies - the long, expensive AI work that does not belong in a request.

Two of the three canonical async workloads for an AI service live here:

    run_ingest      ingestion pipeline - chunk -> embed -> index a corpus
    run_batch_eval  batch eval run     - score the golden set on a schedule

(The third, a scheduled backfill, is `run_ingest` again with a different corpus.)

These functions know nothing about queues. They take a job id, do the work, and
report progress and results through the store. That is deliberate: the SAME
function body is what a local worker thread runs and what a Celery worker process
runs, so switching QUEUE_BACKEND changes where the work happens and nothing about
what the work is.

Two rules every job body here follows:

1. **Idempotent.** Retries are not an edge case, they are the normal operating
   condition. `run_ingest` upserts by a stable `doc_id`, so re-running a job that
   died halfway re-indexes nothing.
2. **Loud on failure.** An exception is recorded on the job row with its type and
   message before it is re-raised for the queue's retry logic. A worker that dies
   silently is worse than one that dies noisily.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from app.config import get_settings
from app.jobs import get_store
from app.llm import answer as llm_answer
from app.llm import embed_batch, retrieve_context
from app.scoring import score_groundedness

logger = logging.getLogger(__name__)


def _chunks_for(doc_id: str, n: int) -> list[str]:
    """Stand-in for a real document chunker."""
    return [f"{doc_id} :: chunk {i}" for i in range(n)]


def run_ingest(job_id: str, corpus: str, documents: int, step_delay: float | None = None) -> dict[str, Any]:
    """Chunk -> embed -> index a corpus. Idempotent. Reports progress as it goes.

    Two corpus names are wired to fail, so both failure shapes can be demonstrated
    without editing code:

    ``*flaky*``   TRANSIENT: dies halfway through the first attempt only. The retry
                  re-runs from the top and, because of the upsert, re-indexes
                  nothing - total indexed documents still equals the corpus size.
                  Set IDEMPOTENT_INGEST=false and the same retry double-indexes the
                  first half instead.
    ``corrupt-*`` POISON: fails on its third document, every attempt, identically.
                  Retrying is useless, which is why the queue gives up after
                  JOB_MAX_RETRIES and dead-letters it for a human.
    """
    s = get_settings()
    store = get_store()
    delay = s.ingest_step_delay if step_delay is None else step_delay
    attempt = (store.get(job_id) or {}).get("attempts", 1)

    store.update(job_id, state="started", progress=0)
    newly_indexed = ((store.get(job_id) or {}).get("result") or {}).get("newly_indexed", 0)
    try:
        for i in range(documents):
            doc_id = f"{corpus}:{i}"

            if "corrupt" in corpus and i == 2:
                raise ValueError(f"cannot parse document {doc_id} - malformed PDF header")
            if "flaky" in corpus and attempt <= 1 and i == documents // 2:
                raise ConnectionError(f"embedding backend unavailable at {doc_id}")

            vectors = embed_batch(_chunks_for(doc_id, s.chunks_per_document))
            write = store.upsert_doc if s.idempotent_ingest else store.insert_doc
            if write(doc_id, corpus, len(vectors)):
                newly_indexed += 1

            store.update(job_id, progress=int((i + 1) / documents * 100))
            if delay:
                time.sleep(delay)

        result = {
            "corpus": corpus,
            "documents": documents,
            "newly_indexed": newly_indexed,
            "chunks": documents * s.chunks_per_document,
        }
        store.update(job_id, state="done", progress=100, result=result, error=None)  # clear a prior attempt's error
        logger.info("ingest done job_id=%s newly_indexed=%d/%d", job_id, newly_indexed, documents)
        return result
    except Exception as exc:
        # Record WHY, then re-raise. The job body never writes a terminal STATE:
        # whether this failure means "retrying" or "dead_letter" is the queue's call,
        # and a body that guessed would make the poller flicker through a state the
        # job is not actually in.
        # Carry the partial count so the retry resumes rather than restarts it: the
        # documents attempt 1 indexed are still newly-indexed BY THIS JOB.
        store.update(job_id, error=f"{type(exc).__name__}: {exc}",
                     result={"newly_indexed": newly_indexed, "partial": True})
        logger.exception("ingest failed job_id=%s", job_id)
        raise


#: The nightly eval's questions. Tiny on purpose - a real adversarial harness runs
#: a much larger golden set on the same schedule.
GOLDEN_QUESTIONS = [
    "billing-api is failing its readiness check, what is wrong?",
    "the billing-api disk filled again an hour after I cleared it",
    "how do I safely restart billing-api after reclaiming disk space?",
    "what fills the billing-api disk?",
    "give me the remediation steps for billing-api readiness failure",
]


def run_batch_eval(job_id: str, sample: int, step_delay: float | None = None) -> dict[str, Any]:
    """Score a sample of the golden set - the nightly eval, as a background job.

    Produces a **pass rate**, the same shape the CI gate uses: each case passes at or
    above ``BATCH_EVAL_THRESHOLD``, and ``pass_rate`` is the fraction that passed. That
    is the number an observability layer wires to a drift alert - a CI gate checks it at
    merge time, this job checks it continuously in production.

    There is something fitting here: the loop that watches whether the system still
    works is drained by the same queue, the same workers, under the same retry policy
    as the work it watches. Eval-first at production scale is a scheduled job, not a
    script someone remembers to run.
    """
    s = get_settings()
    store = get_store()
    delay = s.batch_eval_step_delay if step_delay is None else step_delay
    threshold = s.batch_eval_threshold

    store.update(job_id, state="started", progress=0)
    try:
        questions = GOLDEN_QUESTIONS[:sample]
        scores: list[float] = []
        for i, question in enumerate(questions):
            # Score the golden set the way /ask scores a live answer: run the REAL
            # answer path, then the REAL groundedness scorer. An eval that measures
            # something other than what you ship tells you nothing about what you
            # ship - so this is deliberately the same two calls the route makes.
            out = llm_answer(question, retrieve_context(question))
            scores.append(score_groundedness(out["answer"], out["citations"]))
            store.update(job_id, progress=int((i + 1) / len(questions) * 100))
            if delay:
                time.sleep(delay)

        passed = sum(1 for sc in scores if sc >= threshold)
        pass_rate = round(passed / len(scores), 3)
        result = {
            "sampled": len(questions),
            "passed": passed,
            "pass_rate": pass_rate,
            "threshold": threshold,
            "mean_score": round(sum(scores) / len(scores), 3),
            "scores": scores,
        }
        store.update(job_id, state="done", progress=100, result=result, error=None)  # clear a prior attempt's error
        logger.info(
            "batch eval done job_id=%s pass_rate=%.3f (%d/%d, threshold %.2f)",
            job_id, pass_rate, passed, len(scores), threshold,
        )
        return result
    except Exception as exc:
        store.update(job_id, error=f"{type(exc).__name__}: {exc}")
        logger.exception("batch eval failed job_id=%s", job_id)
        raise


#: The dispatch table the queue uses to turn a job kind into a callable. Both
#: backends read this, so adding a workload means adding one entry here.
JOB_KINDS = {
    "ingest": run_ingest,
    "batch_eval": run_batch_eval,
}


def run_job(kind: str, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Run one job by kind. Raises on an unknown kind - a typo must not be silent."""
    fn = JOB_KINDS.get(kind)
    if fn is None:
        raise KeyError(f"unknown job kind: {kind}")
    return fn(job_id, **payload)
