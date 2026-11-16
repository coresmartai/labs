"""FastAPI routes for ReliabilityKit.

  GET  /              -> serve browser UI (index.html)
  GET  /health        -> liveness + pinned model, candidate model, active prompt version & SHA
  GET  /readme        -> render README.md as dark-themed HTML
  POST /diagnose      -> hallucination debugger: signals in, root cause + fix out
  POST /generate      -> Pydantic enforcement + parsing-fallback ladder
  POST /upgrade-check -> frozen-test-set A/B between baseline and candidate model
  GET  /prompts       -> the versioned prompt registry (tag + SHA + active)
  GET  /canary        -> canary share, per-arm counts and failure rates (TASK 4)
  POST /canary        -> set the canary share at runtime; 0 is the rollback (TASK 4)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from app import canary, llm
from app.config import get_settings
from app.debugger import diagnose as run_diagnose
from app.enforcement import CIRCUIT_OPEN_MESSAGE, breaker_is_open, enforce, record_model_failure
from app.prompts import get_prompt, registry, resolve_tag, sha_for
from app.schemas import (
    Diagnosis,
    DiagnoseRequest,
    EnforcementResult,
    GenerateRequest,
    PromptRecord,
    UpgradeCheckRequest,
    UpgradeReport,
)
from app.decision_log import append_entry
from app.upgrade import SCORING_PROMPT_SHA, frozen_set_hash, live_predict, load_frozen_set, run_ab

settings = get_settings()
logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("reliabilitykit")

app = FastAPI(title="ReliabilityKit", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    s = get_settings()
    return {
        "status": "ok",
        "model": s.openai_model,
        "models": {"production": s.openai_model, "candidate": s.candidate_model},
        "prompt_version": s.prompt_version,
        "prompt_sha": sha_for(s.prompt_version),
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
        "<title>ReliabilityKit - README</title>"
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


@app.post("/diagnose", response_model=Diagnosis)
def diagnose(req: DiagnoseRequest) -> Diagnosis:
    """Walk the four-root-cause decision tree. No LLM, no network - fully reproducible."""
    logger.info("diagnose request: parsed=%s hits=%s", req.output_parsed, req.retrieval_hits)
    return run_diagnose(req)


@app.post("/generate", response_model=EnforcementResult)
def generate(req: GenerateRequest) -> EnforcementResult:
    """Generate structured fields with the enforcement ladder behind it.

    `force_fallback=True` injects an unparseable first output so the correction-prompt
    rung can be exercised on demand. Once the breaker is open, every request gets a 503
    before any model call.
    """
    s = get_settings()

    # Fail fast: an open circuit means the model is never called at all -
    # the guard lives here, before the generation call, not only inside enforce().
    if breaker_is_open():
        raise HTTPException(status_code=503, detail=CIRCUIT_OPEN_MESSAGE)

    # Resolve once, then render, stamp and hash the SAME tag - so the result never names one
    # prompt while carrying the SHA of another.
    tag = resolve_tag(s.prompt_version)
    prompt = get_prompt(tag, text=req.text)
    # TASK 4: pick the arm for this caller, sticky by key, and serve that arm's model.
    arm = canary.arm_for(req.request_key or req.text)
    model = canary.model_for(arm)

    def correct(bad: str, error: str) -> str:
        # The incident text goes back in with the error. Without it the model has nothing to
        # extract from, and "corrects" the bad output into a valid object about nothing.
        fix = (
            f"Your previous output was rejected: {error}.\n"
            "Return ONLY a JSON object with keys summary (string), "
            'severity (one of "low","medium","high","critical"), action_required (boolean), '
            "extracted from the incident text below.\n\n"
            f"Incident text:\n{req.text}\n\n"
            f"Previous output:\n{bad}"
        )
        return llm.complete(fix, model=model)

    # Both the first generation AND the correction rung inside enforce() call the model, and
    # either can fail. Each failure is a 502 (the documented contract, never an unhandled 500)
    # and each counts toward the breaker: the correction call is counted inside enforce(), the
    # generation call here - it is the one a provider outage hits first.
    try:
        raw = ("The incident looks pretty bad to me." if req.force_fallback
               else llm.complete(prompt, model=model))
    except llm.ModelCallError as exc:  # provider/key/network error - surface, don't crash
        record_model_failure()
        canary.record(arm, ok=False)
        raise HTTPException(status_code=502, detail=f"model call failed: {exc}")
    try:
        result = enforce(raw, correct=correct, model=model,
                         prompt_version=tag, prompt_sha=sha_for(tag))
    except llm.ModelCallError as exc:  # the correction call failed; enforce() already counted it
        logger.exception("correction call failed")
        canary.record(arm, ok=False)
        raise HTTPException(status_code=502, detail=f"model call failed: {exc}")

    # 503 only when the circuit REFUSED this request. The request that trips the breaker ran
    # the whole ladder, so it returns its own result: ok=false, rung="exhausted", circuit_open.
    if result.rung == "circuit_breaker":
        raise HTTPException(status_code=503, detail=result.error)
    canary.record(arm, ok=result.ok)
    return result


@app.post("/upgrade-check", response_model=UpgradeReport)
def upgrade_check(req: UpgradeCheckRequest) -> UpgradeReport:
    """A/B two model versions on the frozen test set; return promote/hold/rollback verdict."""
    s = get_settings()
    baseline = req.baseline_model or s.openai_model
    candidate = req.candidate_model or s.candidate_model
    # No candidate, nothing to compare. The app still runs without one - only the gate
    # refuses, before any model call, and says how to fix it.
    if not candidate.strip():
        raise HTTPException(status_code=400, detail="no candidate model: set CANDIDATE_MODEL, "
                            "or pass candidate_model in the request")
    if not baseline.strip():
        raise HTTPException(status_code=400, detail="no baseline model: set OPENAI_MODEL, "
                            "or pass baseline_model in the request")

    # TODO(TASK 3): if expect_frozen_set_hash or expect_scoring_prompt_sha is given and does
    # not match what would be scored, answer 409 BEFORE any model call.
    try:
        report = run_ab(baseline, candidate, live_predict)   # the same call eval_run.py makes
    except FileNotFoundError as exc:                         # the server's own config: 500, not 404
        raise HTTPException(status_code=500, detail=f"frozen test set missing: {exc}")
    except ValueError as exc:                                # empty/malformed set: refuse, never promote
        raise HTTPException(status_code=500, detail=f"frozen test set unusable: {exc}")
    except Exception as exc:
        logger.exception("upgrade check failed")
        raise HTTPException(status_code=502, detail=f"upgrade check failed: {exc}")
    # TODO(TASK 5): if req.log, append_entry(report).
    return report


# TODO(TASK 4): GET /canary returns canary.snapshot(); POST /canary {"share": n} calls
# canary.set_share and answers 422 for anything that is not an int 0 to 100.


@app.get("/prompts", response_model=list[PromptRecord])
def prompts() -> list[PromptRecord]:
    """The versioned prompt registry - what the regression CI keys off."""
    return [PromptRecord(**row) for row in registry()]
