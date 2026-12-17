"""FastAPI routes for BudgetGuard - CostGuard plus the five Project 32 guards.

  GET  /              -> serve browser UI (index.html)
  GET  /health        -> liveness + the three tier model pins + cache/approval flags + both caps
  GET  /readme        -> render README.md as dark-themed HTML

  # --- the cost-aware router ---
  POST /route         -> classify a task, route to the cheapest capable model, cache, measure
  GET  /report        -> the weekly cost report (last `report_window_days`, measured savings)

  # --- the cost measurement middleware (every route) ---
  any response whose request recorded a model call carries X-CostGuard-Cost-USD - what it
  bought, 0.000000 for a local cache hit; the diagnosis runs after the 202 has gone, so its
  spend is in the ledger and /report, not on a header

  # --- the event-driven SRE bot ---
  POST /webhook/alert -> VERIFY the HMAC signature (401), ack 202, hand the diagnosis to a job
  GET  /actions       -> list every accepted/pending/decided action (the audit trail)
  GET  /actions/{id}  -> one action - what the UI polls after the 202
  POST /approve       -> AUTHENTICATED resume of a paused action by an on-call approver: approve
                         (execute) or reject
  POST /undo          -> AUTHENTICATED reversal of an executed action, where a reversal exists
"""
from __future__ import annotations

import json
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import ValidationError

from app import llm, oncall, security, sre, store
from app.budget import BudgetExceeded, TeamBudgetExceeded
from app.config import get_settings
from app.cost import get_ledger, metered_request, unpriced_models
from app.router import parse_force_tier, route as run_route
from app.schemas import (
    Alert,
    AlertAccepted,
    ApprovalDecision,
    CostReport,
    Diagnosis,
    PendingAction,
    RouteRequest,
    RouteResponse,
    UndoRequest,
)

settings = get_settings()
logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("budgetguard")


def _diagnose(alert: Alert) -> Diagnosis:
    """The live diagnoser: LLM root-cause analysis, with the deterministic rule engine as the
    fallback when the model cannot be reached, the alert's diagnosis has reached the cost
    ceiling, or the diagnoser itself fails - an incident is never left undiagnosed. An unusable
    reply is not a fallback case - it goes back to the job, which asks again inside its
    iteration budget."""
    try:
        return llm.diagnose(alert)
    except sre.UnusableDiagnosis:
        raise                               # the job asks again, inside its iteration budget
    except BudgetExceeded as exc:
        logger.warning("diagnosis spend for this alert is at the ceiling (%s) - "
                       "falling back to the rule engine", exc)
        return sre.rule_diagnose(alert)
    except llm.ModelError as exc:
        logger.warning("LLM diagnosis failed (%s) - falling back to the rule engine", exc)
        return sre.rule_diagnose(alert)
    except Exception:
        # not the provider - a bug in our own code. It still falls back, but with its traceback,
        # so it is never mistaken for a model outage
        logger.exception("diagnoser raised unexpectedly - falling back to the rule engine")
        return sre.rule_diagnose(alert)


def _diagnoser():
    """The diagnoser a job runs with: LLM-backed live, None for the rule engine (tests/replay)."""
    return _diagnose if get_settings().use_llm_diagnosis else None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Create the SQLite table on startup (the paused action outlives the process), warn about
    any tier pin missing from the price list and any dev secret still in use, recover what a
    dead process left half-done, and close the connection on shutdown."""
    store.init_db()
    unpriced_models()
    security.insecure_defaults()
    requeued = sre.recover_interrupted()
    if requeued:
        # one job per re-queued action, on a worker thread - a diagnosis can take minutes, and
        # the server should not wait for it before taking traffic
        diagnoser = _diagnoser()
        threading.Thread(target=lambda: [sre.run_diagnosis_job(diagnoser) for _ in requeued],
                         name="recovery", daemon=True).start()
    # Project 32, Task 2: sweep for approvals nobody answered, so expiry reaches a person even
    # when no one tries to approve late.
    stop = threading.Event()

    def sweep() -> None:
        while not stop.wait(get_settings().expiry_sweep_s):
            try:
                sre.expire_overdue()
            except Exception:
                logger.exception("expiry sweep failed")

    threading.Thread(target=sweep, name="expiry-sweep", daemon=True).start()
    yield
    stop.set()
    store.reset_connection()


app = FastAPI(title="BudgetGuard", version="0.1.0", lifespan=lifespan)

# The header the cost measurement middleware stamps on every response that bought tokens.
COST_HEADER = "X-CostGuard-Cost-USD"


@app.exception_handler(RequestValidationError)
async def request_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """A 422 that says what is wrong with each field without echoing the value back.

    FastAPI's default handler returns each bad value as `input`: the caller already has it, it
    can be most of the request body, and a value that cannot be encoded as UTF-8 at all - a lone
    surrogate escaped in the JSON - turns the 422 into a 500 while it is being written.
    """
    errors = [{k: v for k, v in e.items() if k != "input"} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})


@app.middleware("http")
async def cost_measurement(request: Request, call_next):
    """COST MEASUREMENT MIDDLEWARE - price every request that recorded a model call.

    Every call the ledger records while this request runs lands in the request's own meter, and
    the total leaves on a response header. Any endpoint that routes through CostGuard is metered
    this way without a line of its own code changing - that is what makes it middleware.
    """
    with metered_request() as spend:
        response = await call_next(request)
    if spend:
        response.headers[COST_HEADER] = f"{sum(spend):.6f}"
    return response


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    """Refuse an oversized request body BEFORE reading it - the webhook would otherwise read all
    of it into memory just to find the signature does not match.

    The check is the declared Content-Length, and the server holds the body to it. A body that
    declares no length (chunked transfer) could be any size, so it is a 411 Length Required:
    every client this app serves - the browser, curl, requests - sends one.
    """
    if request.method in ("POST", "PUT", "PATCH"):
        length = request.headers.get("content-length")
        if length is None:
            return JSONResponse(status_code=411, content={"detail": {"error": "length_required"}})
        limit = get_settings().max_body_bytes
        if not length.isdigit() or int(length) > limit:
            return JSONResponse(status_code=413, content={"detail": {
                "error": "body_too_large", "max_bytes": limit}})
    return await call_next(request)


# Registered last, so it wraps everything above: a 411 or 413 carries CORS headers too, and the
# browser UI can read it instead of reporting a CORS error.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[COST_HEADER],
)


@app.get("/health")
def health() -> dict[str, Any]:
    s = get_settings()
    return {
        "status": "ok",
        "model": s.large_model,   # the frontier pin, for the course-wide health chip
        "models": {"small": s.small_model, "medium": s.medium_model, "large": s.large_model},
        "cache_enabled": s.cache_enabled,
        "approval_required": s.approval_required,
        # The two caps, surfaced: a limit you cannot see is a limit nobody trusts.
        "max_iterations": s.max_iterations,
        "cost_ceiling_usd": s.cost_ceiling_usd,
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
        "<title>BudgetGuard - README</title>"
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


# ── The cost-aware router ────────────────────────────────────────────────────────

@app.post("/route", response_model=RouteResponse)
def route(req: RouteRequest) -> RouteResponse:
    """Classify, route to the cheapest capable model, cache, and return a measured cost."""
    def generate(prompt: str, model: str):
        return llm.complete(prompt, model)

    try:
        parse_force_tier(req.force_tier)      # a bad force_tier is the caller's error - 400
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"invalid force_tier: {exc}")
    # TODO(TASK 4): a team not on settings.teams is a 422 {"error": "unknown_team", ...}.

    try:
        return run_route(req.task, generate, force_tier=req.force_tier)   # TODO(TASK 4): tags
    except TeamBudgetExceeded as exc:   # Task 5: the team's daily budget, BEFORE any spend
        raise HTTPException(status_code=429, detail={
            "error": "team_budget_exceeded",
            "team": exc.team,
            "spent_today_usd": exc.spent,
            "projected_usd": exc.projected,
            "budget_usd": exc.budget,
        })
    except BudgetExceeded as exc:   # the cost ceiling fired BEFORE any spend
        raise HTTPException(status_code=413, detail={
            "error": "cost_ceiling_exceeded",
            "projected_usd": exc.projected,
            "ceiling_usd": exc.ceiling,
        })
    except llm.ModelTimeout as exc:   # the model ran past model_timeout_s; the call was cut off
        raise HTTPException(status_code=504, detail={
            "error": "model_timeout",
            "timeout_s": exc.timeout_s,
        })
    except llm.ModelError as exc:   # the provider refused or failed: key, rate limit, network
        # the provider's text stays in the log: it can name the key ("Incorrect API key provided:
        # sk-...abcd"), and the caller of /route has no business seeing that
        logger.warning("model call failed: %s", exc)
        raise HTTPException(status_code=502, detail={"error": "model_call_failed"})


@app.get("/report", response_model=CostReport)
def report() -> CostReport:
    """The weekly cost report - the last `report_window_days` (7) of actual spend vs the
    all-frontier baseline."""
    return get_ledger().report()


# ── The event-driven SRE bot ─────────────────────────────────────────────────────

@app.post("/webhook/alert", status_code=202, response_model=AlertAccepted)
async def webhook_alert(request: Request, background: BackgroundTasks,
                        response: Response) -> AlertAccepted:
    """Verify the signature, ACK WITH A 202, and hand the diagnosis to a background job.

    The handler does three cheap things and nothing else: verify, validate, enqueue. Diagnosis
    can easily outlive an HTTP request - an LLM reasoning through a root cause is not
    sub-second - and a slow ack makes the monitor assume failure and retry, so now you are
    processing the same incident three times.

    The 202 body is a RECEIPT, not a diagnosis: `{action_id, fingerprint, status, duplicate}`.
    The UI polls `GET /actions/{action_id}` for the rest.
    """
    raw = await request.body()
    event_id = request.headers.get(security.WEBHOOK_ID_HEADER)
    try:
        security.verify_webhook(raw, request.headers.get(security.WEBHOOK_SIG_HEADER),
                                request.headers.get(security.WEBHOOK_TS_HEADER), event_id)
    except security.SignatureError as exc:
        logger.warning("rejected unsigned/bad-signature webhook: %s", exc)
        raise HTTPException(status_code=401, detail={"error": "invalid_signature"})

    try:
        # JSON exchanged between systems must be UTF-8 (RFC 8259 §8.1); anything else is the
        # sender's error, so it is a 422 like any other malformed payload.
        body = raw.decode("utf-8")
    except UnicodeDecodeError:
        logger.warning("signed but non-UTF-8 alert payload")
        raise HTTPException(status_code=422, detail={"error": "body_not_utf8"})
    try:
        alert = Alert.model_validate_json(body)
    except ValidationError as exc:
        # We parse the RAW BYTES ourselves - that is what keeps the signature honest - so this
        # never reaches FastAPI's request-validation layer and the 422 is ours to raise. Without
        # this the malformed payload would surface as a 500, which is a lie: the server is fine,
        # the payload is not.
        logger.warning("signed but malformed alert payload: %s", exc.error_count())
        raise HTTPException(status_code=422, detail=json.loads(exc.json(include_input=False)))
    logger.info("alert accepted: %s/%s", alert.service, alert.severity)

    # TODO(TASK 1): a repeated event id is answered 200 with the first delivery's receipt
    # (duplicate: true) and nothing new happens. See store.claim_event.

    # TODO(TASK 3): a "resolved" alert goes to sre.resolve_alert and never opens an incident.
    # With no open incident, the receipt is action_id "" and status "no_open_incident".

    action, duplicate = sre.accept_alert(alert)
    if not duplicate:
        # Live diagnosis is LLM-backed by default; tests/replay set use_llm_diagnosis=False to
        # run the deterministic rule engine (run_diagnosis_job's default) key-free.
        background.add_task(sre.run_diagnosis_job, _diagnoser())   # the handoff - the 202 is gone
    return AlertAccepted(action_id=action.id, fingerprint=action.fingerprint,
                         status=action.status, duplicate=duplicate)


@app.get("/actions", response_model=list[PendingAction])
def actions() -> list[PendingAction]:
    """Every accepted/pending/decided action - the audit trail behind the approval gate."""
    return sre.list_actions()


@app.get("/actions/{action_id}", response_model=PendingAction)
def action_by_id(action_id: str) -> PendingAction:
    """One action. This is what the UI polls after the 202 until the diagnosis lands."""
    action = sre.get_action(action_id)
    if action is None:
        raise HTTPException(status_code=404, detail=f"unknown action_id: {action_id}")
    return action


@app.post("/approve", response_model=PendingAction)
def approve(decision: ApprovalDecision,
            authorization: str | None = Header(default=None)) -> PendingAction:
    """Resume a paused action - AUTHENTICATED. An open approve route is an open remediation button.

    401 without a valid bearer token, 403 if the named approver is not on call, 404 on an
    unknown id, 409 if the action is not at the gate (still `accepted` - the diagnosis has not
    landed; or `diagnosis_failed` - it never will). The approver's email is recorded as
    `decided_by`.
    """
    try:
        security.verify_approver(authorization)
    except security.AuthError as exc:
        logger.warning("rejected unauthenticated approval: %s", exc)
        raise HTTPException(status_code=401, detail={"error": "unauthorized"})
    try:
        approver = oncall.verify_on_call(decision.approver or "")
    except oncall.NotOnCall:
        raise HTTPException(status_code=403, detail={"error": "not_on_call"})

    try:
        return sre.decide(decision.action_id, decision.approve, approver)
    except sre.Conflict as exc:
        error = "not_yet_diagnosed" if exc.status == "accepted" else "not_at_gate"
        # TODO(TASK 2): an expired action is "approval_expired"
        raise HTTPException(status_code=409, detail={
            "error": error,
            "action_id": exc.action_id,
            "status": exc.status,
        })
    except KeyError:
        raise HTTPException(status_code=404, detail=f"unknown action_id: {decision.action_id}")


@app.post("/undo", response_model=PendingAction)
def undo(request: UndoRequest,
         authorization: str | None = Header(default=None)) -> PendingAction:
    """Reverse an executed action - AUTHENTICATED, like /approve: an undo changes production too.

    401 without a valid bearer token, 403 if the named approver is not on call, 404 on an unknown
    id, 409 if the action has not executed (`not_executed`) or is one-way (`not_reversible`).
    Undoing twice is a no-op. The approver's email is recorded as `undone_by`.
    """
    try:
        security.verify_approver(authorization)
    except security.AuthError as exc:
        logger.warning("rejected unauthenticated undo: %s", exc)
        raise HTTPException(status_code=401, detail={"error": "unauthorized"})
    try:
        approver = oncall.verify_on_call(request.approver or "")
    except oncall.NotOnCall:
        raise HTTPException(status_code=403, detail={"error": "not_on_call"})

    try:
        return sre.undo(request.action_id, approver)
    except sre.NotReversible as exc:
        raise HTTPException(status_code=409, detail={"error": "not_reversible",
                                                     "action_id": exc.action_id})
    except sre.Conflict as exc:
        raise HTTPException(status_code=409, detail={"error": "not_executed",
                                                     "action_id": exc.action_id,
                                                     "status": exc.status})
    except KeyError:
        raise HTTPException(status_code=404, detail=f"unknown action_id: {request.action_id}")
