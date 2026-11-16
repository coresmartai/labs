"""FastAPI routes for DeployCore - the async queue plus the observable answer path.

  GET  /               -> serve browser UI (index.html)
  GET  /health         -> liveness probe with the pinned model + queue backend
  GET  /version        -> provenance triple: prompt_version, model, git_sha
  GET  /readme         -> render README.md as dark-themed HTML
  POST /ask            -> answer a question; returns metrics + a real OTel span tree
  POST /ingest         -> enqueue a corpus ingestion; returns 202 + a job id
  POST /batch-eval     -> enqueue the nightly eval run; returns 202 + a job id
  GET  /jobs/{job_id}  -> poll one job: state / progress / attempts / result
  GET  /queue/stats    -> queue depth, worker count, job counts, dead-letter count
  GET  /queue/dead-letters -> jobs that exhausted their retries, waiting for a human
  GET  /metrics/latency -> /ask p50/p95/p99 from a configured histogram (TASK 2)
  GET  /alerts          -> quality-drift alerts from the nightly eval history (TASK 3)

The job handlers are thin on purpose: validate, enqueue, hand back a ticket. The
``/ask`` handler is the one that does real work in-request - and it is wrapped in a
real OpenTelemetry trace so cost and quality are attributable per request, which is
exactly what an observability system reads.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from app.config import get_settings
from app.alerts import active_alerts, recent_runs
from app.jobs import get_store
from app.metrics import latency_histogram
from app.llm import answer as llm_answer
from app.llm import retrieve_context
from app.otel import current_trace_id, pop_trace, set_custom, set_semconv, setup_tracing, tracer
from app.queue import get_job, get_queue, submit
from app.scoring import score_groundedness
from app.schemas import (
    AskRequest,
    AskResponse,
    BatchEvalRequest,
    Citation,
    DeadLetterItem,
    IngestRequest,
    JobStatus,
    QueueStats,
    Span,
    VersionInfo,
)

settings = get_settings()
logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("deploycore")

app = FastAPI(title="DeployCore", version="0.1.0")

# Real OpenTelemetry: TracerProvider + exporters + FastAPI HTTP spans.
setup_tracing(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    """Answer one question, wrapped in a real OTel trace.

    The span tree is: ``ask`` (root) -> ``retrieve_context``, ``llm.chat``,
    ``score_groundedness``. The model span (``llm.chat``) carries the semconv
    ``gen_ai.*`` token/model attributes AND our CUSTOM ``cost_usd`` /
    ``prompt.version`` / ``user_id`` / ``route``. The quality score is NOT here: it
    belongs to the ``score_groundedness`` span, and is repeated on the root.
    """
    if not req.question.strip():
        raise HTTPException(status_code=422, detail="question must not be empty")

    s = get_settings()

    # One real OTel trace. `ask` is the root of OUR work; its parent is the HTTP
    # server span FastAPIInstrumentor opened. Every span below shares the trace id.
    with tracer.start_as_current_span("ask") as root:
        trace_id = current_trace_id()
        set_custom(root, "prompt.version", s.prompt_version)
        set_custom(root, "user_id", req.user_id)
        set_custom(root, "route", "/ask")
        set_custom(root, "question", req.question)   # debug, "temporary"

        with tracer.start_as_current_span("retrieve_context") as rsp:
            context = retrieve_context(req.question)
            set_custom(rsp, "chunks", 2)

        with tracer.start_as_current_span("llm.chat") as lsp:
            out = llm_answer(req.question, context)
            # semconv - the GenAI conventions are Development status, not stable.
            set_semconv(lsp, "gen_ai.request.model", out["model"])
            set_semconv(lsp, "gen_ai.usage.input_tokens", out["input_tokens"])
            set_semconv(lsp, "gen_ai.usage.output_tokens", out["output_tokens"])
            set_semconv(lsp, "gen_ai.response.finish_reasons", out["finish_reason"])
            # CUSTOM - there is no standard cost attribute, so cost_usd is ours.
            set_custom(lsp, "cost_usd", out["cost_usd"])
            # TODO(TASK 1): stamp price_table.version (CUSTOM) and the cache-read token
            # count (semconv gen_ai.usage.cache_read.input_tokens) on this span.
            set_custom(lsp, "prompt.version", s.prompt_version)
            set_custom(lsp, "user_id", req.user_id)
            set_custom(lsp, "route", "/ask")

        with tracer.start_as_current_span("score_groundedness") as gsp:
            groundedness = score_groundedness(out["answer"], out["citations"])
            # semconv - the GenAI conventions DO define evaluation attributes, so a
            # per-request quality score has a standard home. Use it, do not invent one.
            set_semconv(gsp, "gen_ai.evaluation.name", "groundedness")
            set_semconv(gsp, "gen_ai.evaluation.score.value", groundedness)
            set_custom(gsp, "groundedness", groundedness)

        set_custom(root, "groundedness", groundedness)
        set_custom(root, "cost_usd", out["cost_usd"])

    # The root span has ended, so the SpanProcessor holds every ReadableSpan for this
    # trace. The root's own duration IS the total - summing would double-count children.
    spans = pop_trace(trace_id)
    total_ms = next((sp["duration_ms"] for sp in spans if sp["name"] == "ask"), 0)
    # TODO(TASK 2): observe this request's latency in latency_histogram().
    logger.info(
        "ask done model=%s prompt=%s tokens=%d/%d cost=%.4f grounded=%.2f trace=%032x",
        out["model"], s.prompt_version, out["input_tokens"], out["output_tokens"],
        out["cost_usd"], groundedness, trace_id,
    )
    return AskResponse(
        answer=out["answer"],
        model=out["model"],
        prompt_version=s.prompt_version,
        input_tokens=out["input_tokens"],
        output_tokens=out["output_tokens"],
        cost_usd=out["cost_usd"],
        groundedness=groundedness,
        latency_ms=max(total_ms, 1),
        citations=[Citation(**c) for c in out["citations"]],
        trace=[Span(**sp) for sp in spans],
    )


@app.get("/metrics/latency")
def metrics_latency() -> dict[str, Any]:
    """TODO(TASK 2): return latency_histogram().snapshot(). This mean is the wrong number."""
    h = latency_histogram()
    return {"count": h.total, "mean_ms": None}


@app.get("/alerts")
def alerts() -> dict[str, Any]:
    """TASK 3: active quality alerts, plus the recent nightly runs they were judged on."""
    return {"alerts": active_alerts(), "recent_runs": recent_runs(limit=10)}


@app.get("/version", response_model=VersionInfo)
def version() -> VersionInfo:
    """The provenance triple. GIT_SHA is a Dockerfile build arg - dev-local here."""
    s = get_settings()
    return VersionInfo(
        prompt_version=s.prompt_version,
        model=s.openai_model,
        git_sha=os.getenv("GIT_SHA", "dev-local"),
    )


@app.post("/ingest", status_code=202, response_model=None)
def ingest(req: IngestRequest) -> JSONResponse:
    """Enqueue and return. The 202 is the contract: accepted, not completed."""
    job_id = submit("ingest", {"corpus": req.corpus, "documents": req.documents})
    logger.info("ingest enqueued job_id=%s corpus=%s docs=%d", job_id, req.corpus, req.documents)
    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "state": (get_job(job_id) or {}).get("state", "queued"),
            "kind": "ingest",
            "poll": f"/jobs/{job_id}",
        },
    )


@app.post("/batch-eval", status_code=202, response_model=None)
def batch_eval(req: BatchEvalRequest) -> JSONResponse:
    """The nightly eval, on demand - same queue, same workers, same retry policy."""
    job_id = submit("batch_eval", {"sample": req.sample})
    logger.info("batch eval enqueued job_id=%s sample=%d", job_id, req.sample)
    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "state": (get_job(job_id) or {}).get("state", "queued"),
            "kind": "batch_eval",
            "poll": f"/jobs/{job_id}",
        },
    )


@app.get("/jobs/{job_id}", response_model=JobStatus)
def job_status(job_id: str) -> JobStatus:
    """The poll path: queued -> started -> progress% -> done / failed / dead_letter."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job_id")
    return JobStatus(**job)


@app.get("/queue/stats", response_model=QueueStats)
def queue_stats() -> QueueStats:
    """The two production signals in one place.

    Depth climbing while workers are idle -> scale the workers. Dead letters
    climbing -> stop scaling and go read the errors; more workers will not fix a job
    that fails identically every time.
    """
    q = get_queue()
    counts = get_store().counts()
    return QueueStats(
        backend=q.name,
        depth=q.depth(),
        workers=q.workers(),
        queued=counts.get("queued", 0),
        started=counts.get("started", 0),
        retrying=counts.get("retrying", 0),
        done=counts.get("done", 0),
        failed=counts.get("failed", 0),
        dead_letter=counts.get("dead_letter", 0),
        indexed_documents=counts.get("indexed_documents", 0),
    )


@app.get("/queue/dead-letters", response_model=list[DeadLetterItem])
def dead_letters() -> list[DeadLetterItem]:
    """The jobs a human has to look at. An empty list here is the goal state."""
    return [DeadLetterItem(**row) for row in get_store().dead_letters()]


@app.get("/health")
def health() -> dict[str, Any]:
    s = get_settings()
    return {
        "status": "ok",
        "model": s.openai_model,
        "queue_backend": s.queue_backend,
        "result_backend": s.result_backend,
    }


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    idx = Path(__file__).parent.parent / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(idx, media_type="text/html")


@app.get("/readme", include_in_schema=False)
def serve_readme() -> Response:
    try:
        import markdown as _md
    except ImportError:
        raise HTTPException(status_code=503, detail="pip install markdown==3.7")
    readme = Path(__file__).parent.parent / "README.md"
    if not readme.exists():
        raise HTTPException(status_code=404, detail="README.md not found")
    body = _md.markdown(
        readme.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code", "toc"],
    )
    page = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
        "<title>DeployCore - README</title>"
        "<style>body{background:#0d1117;color:#e6edf3;"
        "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;"
        "max-width:900px;margin:40px auto;padding:0 24px;line-height:1.7}"
        "h1,h2,h3{color:#58a6ff;border-bottom:1px solid #30363d;padding-bottom:6px}"
        "code{background:#21262d;padding:2px 6px;border-radius:4px}"
        "pre{background:#161b22;padding:16px;border-radius:8px;overflow-x:auto}"
        "pre code{background:none;padding:0}"
        "table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #30363d;padding:8px 12px;text-align:left}"
        "th{background:#161b22;color:#58a6ff}"
        "a{color:#58a6ff}</style></head><body>" + body + "</body></html>"
    )
    return Response(content=page, media_type="text/html; charset=utf-8")


# Screenshots README.md may embed. A whitelist rather than a StaticFiles mount, so
# path traversal is impossible. Empty in this package: add a name when you add one.
_SCREENSHOTS: tuple[str, ...] = ()


@app.get("/{name}.png", include_in_schema=False)
def serve_screenshot(name: str) -> FileResponse:
    filename = f"{name}.png"
    if filename not in _SCREENSHOTS:
        raise HTTPException(status_code=404, detail=f"unknown image: {filename}")
    path = Path(__file__).parent.parent / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"{filename} not found")
    return FileResponse(path, media_type="image/png")

