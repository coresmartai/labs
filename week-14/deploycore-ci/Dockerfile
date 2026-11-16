# ── DeployCore - production multi-stage image ────────────────────────────────
# Stage 1: builder - has the compilers/headers needed to build wheels.
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first - this layer is cached until requirements.txt changes,
# so a source edit does NOT trigger a full reinstall.
COPY requirements.txt .
RUN python -m venv /venv \
    && /venv/bin/pip install --upgrade pip \
    && /venv/bin/pip install -r requirements.txt

# ── Stage 2: runtime - slim, no compiler, non-root, health-checked ───────────
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/venv/bin:$PATH"

# Provenance - stamped by the CI build, readable at GET /version.
ARG GIT_SHA=dev-local
ENV GIT_SHA=$GIT_SHA
LABEL org.opencontainers.image.revision=$GIT_SHA \
      org.opencontainers.image.title="DeployCore"

# Non-root user - closes the most common container security finding.
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app

# Only the finished venv + app code cross from the builder - no build tools ship.
COPY --from=builder /venv /venv
COPY app/ ./app/
# The golden set ships with the image so GET /eval works in the running container.
COPY data/ ./data/
COPY index.html README.md ./
# The three screenshots GET /readme embeds - without them the page renders broken.
COPY WebUI.png WebUI_eval.png GitHub_new_PR.png ./

USER appuser
EXPOSE 8000

# Health = readiness: the service can load config and report its pinned model.
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
