# ── DeployCore - one image, two roles (API and worker) ──────────────────────
# The API runs `uvicorn`; the worker runs `celery -A app.celery_app worker`.
# Same code, same dependencies, same build - see docker-compose.yml.
#
# Optional: the package runs fine without Docker (QUEUE_BACKEND=local).
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN python -m venv /venv \
    && /venv/bin/pip install --upgrade pip \
    && /venv/bin/pip install -r requirements.txt

# ── Runtime: slim, no compiler, non-root ────────────────────────────────────
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/venv/bin:$PATH"

ARG GIT_SHA=dev-local
ENV GIT_SHA=$GIT_SHA
LABEL org.opencontainers.image.title="DeployCore" \
      org.opencontainers.image.revision=$GIT_SHA

# Non-root user - and Celery refuses to run its worker as root anyway.
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app

COPY --from=builder /venv /venv
COPY app/ ./app/
# The four screenshots README.md embeds - without them GET /readme renders broken.
COPY index.html README.md ./
COPY WebUI_ask_trace.png WebUI_ingest_job.png WebUI_batch_eval.png WebUI_queue_stats.png ./

# The SQLite result backend writes here; compose mounts it as a volume so a
# finished job survives a restart.
RUN mkdir -p /app/data && chown -R appuser:appuser /app/data

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

# Default role: the API. The worker overrides this in docker-compose.yml.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
