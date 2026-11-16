"""FastAPI routes for PRCopilot - Project 26, built on the WorkbenchAI shell.

  GET  /                -> serve the built React UI (dist/index.html)
  GET  /health          -> liveness probe with pinned model
  GET  /readme          -> render README.md as dark-themed HTML
  POST /chat/stream     -> SSE: interleaved token / citation / tool_call / approval frames
  POST /approve         -> human-in-the-loop callback; only here can a gated tool run
  POST /feedback        -> store rating/correction; bridge to offline eval
  GET  /feedback/recent -> recent feedback rows (the read-only DB window)
  GET  /eval/signals    -> queued BreakRAG-shaped eval cases (proof the loop fired)
  GET  /metrics         -> thumbs-down rate and denial rate (TASK 5)

PRCopilot reviews one pull request. The transport, the four frame types, the
gate and the feedback loop are WorkbenchAI's, unchanged; what changes is the
tool set (read the PR, propose a review comment) and five hardening tasks:
safe file reads, line-anchored citations, expiring approvals, an honest done
frame, and denials that feed the eval loop.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app import feedback as fb_store
from app.config import get_settings
from app.llm import stream_turn
from app.schemas import (
    ApprovalRequest,
    ApprovalResult,
    ChatRequest,
    Citation,
    Feedback,
    FeedbackResult,
    Metrics,
    PendingAction,
    ToolTrace,
)
from app.tools import APPROVAL_REQUIRED, execute_tool, tool_catalog_for_model

# The React UI (web/) builds into here - see web/vite.config.js and README section 3.
DIST_DIR = Path(__file__).parent.parent / "dist"

# Read once here only to configure logging at import time. Request paths below
# call get_settings() rather than reusing this snapshot - but note get_settings
# is lru_cached, so a changed .env is only picked up after cache_clear() (which
# is exactly what the test fixture does).
settings = get_settings()
logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("prcopilot")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    fb_store.init_db()
    yield


app = FastAPI(title="PRCopilot", version="0.1.0", lifespan=lifespan)

# In normal use the built UI is served same-origin from this app (fetch calls
# are relative paths), and `npm run dev`'s Vite proxy keeps its requests
# same-origin too - neither needs CORS. This only matters if something calls
# the API with an absolute URL from a different origin - the Vite dev server
# itself (:5173) or `vite preview` (:4173) - which is why those, not :8000,
# are the origins actually listed below.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:4173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# The built React app's JS/CSS bundles (web/ -> dist/assets via `npm run build`).
if (DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=DIST_DIR / "assets"), name="assets")

# Side-effecting actions the stream has parked, waiting on a human. In a real
# deploy this is a row in a table; in-memory is enough to teach the gate.
# Note the leak this accepts: entries are removed only by /approve, so an
# action nobody decides stays here for the life of the process. A table row
# would carry a TTL; the dict deliberately does not.
_PENDING: dict[str, PendingAction] = {}

SYSTEM_PROMPT = (
    "You are PRCopilot, a code-review assistant for one pull request. Call "
    "list_changed_files first, then read_diff for each file you comment on; use "
    "read_file only when you need context the diff does not show. Do not review "
    "from memory. Write a short review (two to four sentences) naming the most "
    "important problems, citing the diff inline with [1], [2] markers in the "
    "order read_diff returned its hunks. When a problem deserves a comment on a "
    "specific line, write the review first, then call post_review_comment in "
    "the same reply with the line and a comment written for the author. Never "
    "claim a comment was posted: a human approves or denies it at the gate."
)

# Upper bound on model turns per request (list files, read a diff or two, then
# the review - which may carry a comment proposal in the same reply). Not a production governance knob - just a
# backstop against a runaway tool-call loop.
MAX_TOOL_TURNS = 4

# Dark-themed wrapper for the rendered README page.
_README_STYLE = (
    "body{background:#0d1117;color:#e6edf3;"
    "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;"
    "max-width:900px;margin:40px auto;padding:0 24px;line-height:1.7}"
    "h1,h2,h3{color:#58a6ff;border-bottom:1px solid #30363d;padding-bottom:6px}"
    "code{background:#21262d;padding:2px 6px;border-radius:4px}"
    "pre{background:#161b22;padding:16px;border-radius:8px;overflow-x:auto}"
    "pre code{background:none;padding:0}"
    "table{border-collapse:collapse;width:100%}"
    "th,td{border:1px solid #30363d;padding:8px 12px;text-align:left}"
    "th{background:#161b22;color:#58a6ff}a{color:#58a6ff}"
)


def _sse(payload: dict[str, Any]) -> str:
    """Encode one SSE frame: data: {json} terminated by a blank line."""
    return f"data: {json.dumps(payload)}\n\n"


def _event_stream(question: str) -> Iterator[str]:
    """The single generator that drives the UI: a real, model-driven tool-calling loop.

    One SSE connection, four content frame types (tool_call, token, citation,
    approval_required) plus the terminal done frame, then the `[DONE]`
    sentinel. The frame *types* are fixed; how many of each appear,
    and in what order, is up to the model.
    It sees a real tool catalog (`tool_catalog_for_model()`) and
    decides per question which files to read, how many times, and whether the
    evidence warrants proposing `post_review_comment` at all.

    What's fixed - and is the actual safety boundary - is the gate:
    `post_review_comment` is parked as a `PendingAction` the instant the model
    asks for it, and `execute_tool()` is never called for it here. The only
    path that can run it is POST /approve.
    """
    message_id = uuid.uuid4().hex[:12]
    settings = get_settings()
    tools = tool_catalog_for_model()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    citations_by_marker: dict[str, Citation] = {}
    seen_markers: set[str] = set()
    # Markers run [1], [2], ... across EVERY search in this request. Restarting
    # the count per call would let a second search silently reassign [1] to a
    # different source while the card for the first one is already on screen.
    next_marker = 1
    acc = ""
    gated = False

    # NOTE - two truncations are silent here. (a) Exhausting this loop: if every
    # turn returns tool_calls we fall through to a normal `done` frame. (b) The
    # likelier one - a turn whose finish_reason is "length" (the model hit
    # max_completion_tokens) takes the same break below and the same `done`.
    # Neither the UI nor the log can tell either from a finished answer. Left
    # as-is so the loop reads plainly.
    # To fix, cheapest first: (1) track the loop variable and log a warning on
    # fall-through, so it is at least diagnosable server-side; (2) add
    # "truncated": True to the done frame and render it, so a cut-off answer is
    # never shown as complete - that one changes the wire contract, so it belongs
    # with the error-frame work rather than on its own.
    for _ in range(MAX_TOOL_TURNS):
        finish_reason = "stop"
        tool_calls: list[dict[str, Any]] = []
        turn_text = ""  # what the model said on THIS turn, for the history below

        for event in stream_turn(messages, tools):
            if event["type"] == "content":
                acc += event["delta"]
                turn_text += event["delta"]
                yield _sse({"type": "token", "delta": event["delta"]})
                for marker, citation in citations_by_marker.items():
                    if marker in acc and marker not in seen_markers:
                        seen_markers.add(marker)
                        yield _sse({"type": "citation", "citation": citation.model_dump()})
            else:  # turn_done
                finish_reason = event["finish_reason"]
                tool_calls = event["tool_calls"]

        if finish_reason != "tool_calls" or not tool_calls:
            break  # the model gave its final answer

        # Drop malformed calls before they reach the history. Skipping one later
        # (the `continue` below) would leave its id in this assistant message with
        # no matching `role: "tool"` reply, and the API rejects that with a 400 on
        # the next turn - mid-stream, after the headers are already sent.
        tool_calls = [c for c in tool_calls if c["name"] and c["id"]]
        if not tool_calls:
            break

        messages.append({
            # Carry this turn's prose back into the history. Dropping it (a bare
            # None) hides from the next turn what the model already said, so it
            # can restate the whole answer - which the UI then appends.
            "role": "assistant",
            "content": turn_text or None,
            "tool_calls": [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in tool_calls
            ],
        })

        for call in tool_calls:
            name = call["name"]
            try:
                args = json.loads(call["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            if not isinstance(args, dict):
                # Valid JSON, wrong shape - '["billing-api"]' parses fine but is a
                # list, and every downstream model declares args as a dict. Without
                # this the stream would die mid-flight with a ValidationError.
                args = {}

            if name in APPROVAL_REQUIRED:
                action = PendingAction(
                    action_id=uuid.uuid4().hex[:12],
                    tool=name,
                    args=args,
                    # The approver needs a rationale, not a restatement: the tool
                    # and args are rendered beside this. Use the model's own words
                    # for this turn, falling back only if it proposed the call silently.
                    reason=turn_text.strip() or f"Model requested {name}({args}).",
                )
                _PENDING[action.action_id] = action
                yield _sse({"type": "approval_required", "action": action.model_dump()})
                gated = True
                continue  # nothing to feed back - no result exists to append

            start = time.perf_counter()
            result = execute_tool(name, args)
            latency_ms = int((time.perf_counter() - start) * 1000)
            trace = ToolTrace(name=name, args=args, result=result, latency_ms=latency_ms, approved=None)
            yield _sse({"type": "tool_call", "trace": trace.model_dump()})

            if name == "read_diff" and result.get("success"):
                for hunk in result.get("hunks", []):
                    if not hunk.get("added"):
                        continue  # a hunk that only deletes has no new line to point at
                    marker = f"[{next_marker}]"
                    next_marker += 1
                    citations_by_marker[marker] = Citation(
                        marker=marker,
                        # TODO(TASK 2): a file name is not evidence. Make source
                        # name the exact new-file lines: path#Lstart-Lend.
                        source=hunk["path"],
                        quote=next((a["code"].strip() for a in hunk["added"] if a["code"].strip()), ""),
                        url=None,
                    )

            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})

        # A marker can already be sitting in `acc` from THIS turn's content if
        # the model streamed prose and called a tool in the same turn (the
        # content arrives before turn_done, which is when we learn about the
        # tool call) - re-scan now that citations_by_marker is up to date, or
        # a cited marker with no card would only surface if a later turn
        # happens to repeat it.
        for marker, citation in citations_by_marker.items():
            if marker in acc and marker not in seen_markers:
                seen_markers.add(marker)
                yield _sse({"type": "citation", "citation": citation.model_dump()})

        if gated:
            break  # execution now waits on a human decision via /approve

    # TODO(TASK 4): this frame says "done" even when the loop ran out of turns
    # or the model stopped with finish_reason "length". Add a `truncated` bool
    # that is true in both cases, and show a banner in the UI when it is.
    yield _sse({"type": "done", "message_id": message_id, "model": settings.openai_model})
    yield "data: [DONE]\n\n"


@app.post("/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    if not req.question.strip():
        raise HTTPException(status_code=422, detail="question must not be empty")
    logger.info("chat/stream: %s", req.question[:80])
    return StreamingResponse(
        _event_stream(req.question),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/approve", response_model=ApprovalResult)
def approve(req: ApprovalRequest) -> ApprovalResult:
    """The only path on which a gated, side-effecting tool may run."""
    # Read first, decide, and only then consume. Popping up front would destroy an
    # action on the 400 below - and the retry would then 404 with "already-decided",
    # which is untrue: nothing was ever decided.
    action = _PENDING.get(req.action_id)
    if action is None:
        raise HTTPException(status_code=404, detail="unknown or already-decided action")

    # TODO(TASK 3): an approval is about the PR as it was when the comment was
    # proposed. Stamp PendingAction.created_at when you park it, and here, if it
    # is older than settings.pending_ttl_seconds, drop it and return HTTP 410.

    if req.decision == "deny":
        _PENDING.pop(req.action_id, None)
        logger.info("approval DENIED for %s (%s)", action.tool, action.action_id)
        return ApprovalResult(action_id=req.action_id, decision="deny", executed=False, result=None)

    # Defence in depth: today only APPROVAL_REQUIRED tools are ever parked, so
    # this branch is unreachable. It stays as a guard - if a future change parks
    # an ungated tool, /approve refuses to be its executor rather than becoming
    # a generic remote-tool-call endpoint.
    if action.tool not in APPROVAL_REQUIRED:
        raise HTTPException(status_code=400, detail="action is not an approval-gated tool")

    # Pop-once, committed here: a second click finds nothing and 404s, so the tool
    # cannot run twice. Atomic under the GIL, which is what makes that claim hold
    # even though FastAPI runs this sync handler in a threadpool.
    if _PENDING.pop(req.action_id, None) is None:
        raise HTTPException(status_code=404, detail="unknown or already-decided action")
    result = execute_tool(action.tool, action.args)
    logger.info("approval APPROVED - executed %s(%s) (%s)", action.tool, action.args, action.action_id)
    return ApprovalResult(action_id=req.action_id, decision="approve", executed=True, result=result)


@app.post("/feedback", response_model=FeedbackResult)
def submit_feedback(fb: Feedback) -> FeedbackResult:
    # Deliberately NOT wrapped in try/except. If init_db() never ran, sqlite3
    # raises `no such table: feedback` and this route 500s loudly. Swallowing
    # it would hide a broken feedback loop behind a 200.
    feedback_id, queued = fb_store.store_feedback(fb)
    logger.info("feedback stored id=%s queued_eval=%s", feedback_id, queued)
    return FeedbackResult(feedback_id=feedback_id, stored=True, eval_signal_queued=queued)


@app.get("/feedback/recent")
def feedback_recent() -> dict[str, Any]:
    return {"rows": fb_store.recent_feedback()}


@app.get("/eval/signals")
def eval_signals() -> dict[str, Any]:
    return {"signals": fb_store.read_eval_signals()}


# TODO(TASK 5): GET /metrics -> Metrics, from fb_store.metrics(). Call
# fb_store.record_decision() on both branches of /approve.


@app.get("/health")
def health() -> dict[str, Any]:
    s = get_settings()
    return {"status": "ok", "model": s.openai_model}


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    idx = DIST_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(
            status_code=404,
            detail="React UI not built - run `npm install && npm run build` in web/",
        )
    return FileResponse(idx, media_type="text/html")


@app.get("/readme", include_in_schema=False)
def serve_readme() -> Response:
    try:
        import markdown as _md
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="The markdown package is not installed - see requirements.txt.",
        ) from exc
    readme = Path(__file__).parent.parent / "README.md"
    if not readme.exists():
        raise HTTPException(status_code=404, detail="README.md not found")
    body = _md.markdown(
        readme.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code", "toc"],
    )
    page = f"<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'><title>PRCopilot - README</title><style>{_README_STYLE}</style></head><body>{body}</body></html>"
    return Response(content=page, media_type="text/html; charset=utf-8")
