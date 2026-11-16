"""FastAPI routes for the prompt-versioning + regression-CI demo.

  GET  /                  -> serve browser UI (index.html)
  GET  /health            -> liveness + pinned model + active prompt version & SHA
  GET  /readme            -> render README.md as dark-themed HTML
  GET  /prompts           -> the versioned prompt registry (tag + SHA + active)
  POST /classify          -> classify a message with the active (or chosen) prompt version
  POST /regression-check  -> run a prompt version against the golden set; return the gate verdict
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from app import llm
from app.config import get_settings
from app.regression import run_regression
from app.registry import UnknownPromptVersion, get_template, list_versions, resolve, sha
from app.schemas import (
    ClassifyRequest,
    ClassifyResponse,
    PromptVersion,
    RegressionReport,
    RegressionRequest,
)

settings = get_settings()
logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("promptversioning")

app = FastAPI(title="PromptVersioning", version="0.1.0")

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
        "prompt_version": s.active_prompt_version,
        "prompt_sha": sha(s.active_prompt_version),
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
        "<title>PromptVersioning - README</title>"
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


@app.get("/prompts", response_model=list[PromptVersion])
def prompts() -> list[PromptVersion]:
    """The versioned prompt registry - what a reviewer sees in the PR."""
    active = get_settings().active_prompt_version
    return [PromptVersion(tag=tag, sha=h, active=(tag == active)) for tag, h in list_versions()]


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest) -> ClassifyResponse:
    """Classify a message with the active prompt version (or an override for A/B).

    A `version` that does not exist is a 404, before any model call - never a quiet swap to
    the active prompt. No `version` at all means the active one. `prompt_version` and
    `prompt_sha` always describe the prompt that actually ran.
    """
    s = get_settings()
    requested = req.version
    try:
        tag = resolve(requested)
    except UnknownPromptVersion as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    template = get_template(tag)
    try:
        intent = llm.classify(req.text, template)
    except Exception as exc:
        logger.exception("classify failed")
        raise HTTPException(status_code=502, detail=f"model call failed: {exc}")
    return ClassifyResponse(intent=intent, model=s.openai_model,
                            prompt_version=tag, prompt_sha=sha(tag),
                            requested_version=requested)


@app.post("/regression-check", response_model=RegressionReport)
def regression_check(req: RegressionRequest) -> RegressionReport:
    """Run the regression gate for a prompt version against the golden set.

    The body carries only `version`. The cases come from the frozen golden set, so
    there is nothing for the caller to supply beyond "which prompt am I gating?".

    The gate scores `llm.complete` - the model's RAW answer - not `llm.classify`.
    Normalising before scoring would hide exactly the regression the gate exists to
    catch: a prompt the model still understands, but that stopped answering with the
    word the contract accepts ("technical issue" normalises to technical; it is not one).
    """
    # Scoring the active prompt in place of the one asked for, and reporting its verdict, would
    # be a green that means nothing - so an unknown version is a 404. No version = the active one.
    try:
        tag = resolve(req.version)
    except UnknownPromptVersion as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    def predict(text: str, template: str) -> str:
        return llm.complete(text, template)

    try:
        return run_regression(tag, predict)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"golden set missing: {exc}")
    except Exception as exc:
        logger.exception("regression check failed")
        raise HTTPException(status_code=502, detail=f"regression failed: {exc}")
