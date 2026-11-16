"""FastAPI routes for DeployCore.

  GET  /          -> serve browser UI (index.html)
  GET  /health    -> liveness probe with the pinned model
  GET  /version   -> provenance triple: prompt_version, model, git_sha
  GET  /readme    -> render README.md as dark-themed HTML
  GET  /*.png     -> the three screenshots the README embeds
  GET  /eval      -> run the golden set and return the gate scorecard
  POST /ask       -> answer one operational question, stamped with its provenance
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from app.config import get_settings
from app.eval import run_eval, score_groundedness
from app.llm import answer_question
from app.schemas import AskRequest, AskResponse, Citation, EvalReport, VersionInfo

settings = get_settings()
logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("deploycore")

app = FastAPI(title="DeployCore", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if not req.question.strip():
        raise HTTPException(status_code=422, detail="question must not be empty")

    s = get_settings()
    t0 = time.perf_counter()
    out = answer_question(req.question)
    grounded = score_groundedness(out["answer"], out["citations"])
    latency_ms = max(int((time.perf_counter() - t0) * 1000), 1)

    logger.info(
        "ask done model=%s prompt=%s grounded=%.2f latency=%dms",
        out["model"], s.prompt_version, grounded, latency_ms,
    )
    return AskResponse(
        answer=out["answer"],
        model=out["model"],
        prompt_version=s.prompt_version,
        groundedness=grounded,
        latency_ms=latency_ms,
        citations=[Citation(**c) for c in out["citations"]],
    )


@app.get("/eval", response_model=EvalReport)
def evaluate() -> EvalReport:
    """The same scorecard `eval_gate.py` turns into a CI exit code.

    Exposed over HTTP so the browser UI can watch the gate pass or fail without
    leaving the app.
    """
    return run_eval()


@app.get("/version", response_model=VersionInfo)
def version() -> VersionInfo:
    """The provenance triple. GIT_SHA is baked into the image by the CI build."""
    s = get_settings()
    return VersionInfo(
        prompt_version=s.prompt_version,
        model=s.openai_model,
        git_sha=os.getenv("GIT_SHA", "dev-local"),
    )


@app.get("/health")
def health() -> dict[str, Any]:
    s = get_settings()
    return {"status": "ok", "model": s.openai_model}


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


# The README embeds three screenshots, so GET /readme needs them served. A
# three-name whitelist rather than a StaticFiles mount: it leaves `/` and `/readme`
# alone, and path traversal is impossible because the name must be one of these.
_SCREENSHOTS = ("WebUI.png", "WebUI_eval.png", "GitHub_new_PR.png")


@app.get("/{name}.png", include_in_schema=False)
def serve_screenshot(name: str) -> FileResponse:
    filename = f"{name}.png"
    if filename not in _SCREENSHOTS:
        raise HTTPException(status_code=404, detail=f"unknown image: {filename}")
    path = Path(__file__).parent.parent / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"{filename} not found")
    return FileResponse(path, media_type="image/png")
