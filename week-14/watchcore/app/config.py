"""Typed settings - loaded once via lru_cache, never read via os.environ in business code."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """DeployCore settings - read from .env once at startup.

    Covers two surfaces: the **queue** (QUEUE_BACKEND / retry policy / result backend)
    and the **observable answer path** (the model pin, PROMPT_VERSION, and the OTel
    exporter behind ``POST /ask``). QUEUE_BACKEND=local gives a real producer/worker
    split (worker threads draining a real queue, with retries, backoff and a dead-letter
    queue) over a durable SQLite result backend, and OTEL_EXPORTER=console prints spans
    to the terminal - so the queue and the trace need no infrastructure.

    The two model calls are NOT symmetrical. ``/ask`` is always live: it goes through
    the OpenAI SDK to the pinned model, so ``OPENAI_API_KEY`` is required and every
    /ask spends real (small) money. ``embed_batch`` is **stubbed** (see app/llm.py) -
    it sleeps and returns fake vectors, so ingestion costs nothing and only pretends
    to take time.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- API key (required - /ask always calls the live model; embed_batch is stubbed) ---
    openai_api_key: str

    # --- Model pins (never a moving "-latest" alias) ---
    openai_model: str = "gpt-5.4-mini-2026-03-17"
    openai_embed_model: str = "text-embedding-3-large"

    request_timeout_seconds: int = 60

    # --- Answer path (POST /ask) - the cost-and-quality trace observability reads ---
    # Prompt version stamped onto every answer span and GET /version.
    prompt_version: str = "answer-v4"

    # --- Observability (real OpenTelemetry SDK - see app/otel.py) ---
    # console -> SimpleSpanProcessor(ConsoleSpanExporter())  [default, zero infra]
    # otlp    -> BatchSpanProcessor(OTLPSpanExporter(otel_endpoint))  [local Jaeger]
    # none    -> no exporter (the collector that feeds the API response still runs)
    otel_exporter: Literal["console", "otlp", "none"] = "console"
    otel_endpoint: str = "http://localhost:4317"
    service_name: str = "deploycore"

    # --- Queue backend ---
    # local  -> worker THREADS in this process draining a real queue. No broker,
    #           no Docker, no Redis. The default, so the package runs anywhere.
    # celery -> real Celery tasks on a Redis broker, drained by a SEPARATE worker
    #           process: `celery -A app.celery_app worker --loglevel=info`
    #           (add `--pool=solo` on Windows).
    queue_backend: Literal["local", "celery"] = "local"
    @property
    def redis_url_safe(self) -> str:
        """The broker URL with its password blanked, for logs.

        Never log `redis_url` itself. A hosted broker URL carries its credential in
        the netloc, so one INFO line at startup puts the password into every log
        file, terminal scrollback and pasted bug report. This is the only form that
        should ever leave the process.
        """
        head, _, tail = self.redis_url.rpartition("@")
        if not head:
            return self.redis_url                  # no credential in the URL
        scheme = head.split("//", 1)[0] + "//" if "//" in head else ""
        return f"{scheme}***:***@{tail}"

    redis_url: str = "redis://localhost:6379/0"
    worker_concurrency: int = 2

    # --- Retry policy. JOB_MAX_RETRIES applies to both backends; RETRY_BACKOFF_SECONDS
    #     is LocalQueue-only (Celery uses its own retry_backoff) - see app/queue.py ---
    job_max_retries: int = 3
    retry_backoff_seconds: float = 0.5

    # --- Result backend (the thing that remembers what the worker did) ---
    # sqlite -> durable; a finished job survives a restart. (default)
    # none   -> FAILURE DEMO: the job runs and the result is thrown away, so
    #           GET /jobs/{id} answers "queued" forever.
    result_backend: Literal["sqlite", "none"] = "sqlite"
    job_db_path: str = "data/jobs.db"

    # --- Batch eval job: the nightly eval produces a pass rate against this floor,
    #     the same shape the CI gate uses (a case passes at or above the threshold). ---
    # ONE threshold, read by both the CI eval gate (eval_gate.py) and the nightly
    # batch eval. Gate at merge, monitor in production: same number, same bar.
    eval_threshold: float = 0.80
    # Added by someone tuning the nightly run so it stopped "failing". The CI gate
    # never reads it. TODO(TASK 3): delete it; the nightly eval uses eval_threshold.
    batch_eval_threshold: float = 0.70

    # --- Observability: cost (TASK 1) ---
    # The price table is a versioned file in app/prices/. A cost computed with last
    # quarter's table is quietly wrong, so the version is stamped onto every span.
    price_table_version: str = "prices-2026-11"

    # --- Observability: latency (TASK 2) ---
    # Histogram bucket upper bounds in ms. Bucket width is the error bound on every
    # percentile you read, so they are chosen around the values we care about.
    # TODO(TASK 2): choose these around the values you care about, and justify them in the README.
    latency_buckets_ms: list[float] = [1000, 10000, 60000]

    # --- Observability: quality drift (TASK 3) ---
    # Page only when this many consecutive nightly runs are below EVAL_THRESHOLD.
    drift_consecutive_runs: int = 2
    alerts_db_path: str = "data/alerts.db"

    # --- Observability: privacy (TASK 4) ---
    # Spans carry metrics and metadata, never content. A string attribute longer than
    # this is almost certainly content (a prompt, an answer) and is refused.
    max_attr_chars: int = 64

    # --- Ingestion job ---
    chunks_per_document: int = 8
    # Per-document delay in the worker - keeps a small demo corpus from finishing
    # before you can watch the progress bar move.
    ingest_step_delay: float = 0.05

    # How long the STUBBED embedder pretends a call takes (see app/llm.py). Each
    # call sleeps this, plus a random 0-100% of it again, so a corpus takes a
    # believable amount of time without spending anything. Set 0 to disable - the
    # test suite does exactly that, otherwise 34 tests would sit here sleeping.
    # Irrelevant once you switch the real OpenAI call back on: then the latency
    # is whatever the API gives you.
    embed_stub_latency_seconds: float = 0.2

    # Per-question pause in the nightly eval. Separate from ingest_step_delay: the two
    # jobs have different shapes and nothing says they should pace the same.
    batch_eval_step_delay: float = 0.05

    # --- FAILURE DEMO: run ingestion INSIDE the request handler instead of
    #     enqueuing it. POST /ingest then blocks until the whole corpus is done -
    #     the 30-second rule, violated live. ---
    ingest_inline: bool = False

    # --- FAILURE DEMO: turn off the idempotent upsert. A retry then re-indexes
    #     everything it already indexed, and the corpus is double-ingested. ---
    idempotent_ingest: bool = True

    # --- App ---
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cache once - .env is read exactly once per process."""
    return Settings()
