"""Tool registry + dispatcher.

Two tools, each a {input_model, output_model, impl, description} entry in
TOOLS. `search_runbook` is read-only and runs inline. `restart_service` is
side-effecting and must pass the approval gate before `execute_tool` is ever
called for it (see app/main.py). `tool_catalog_for_model()` turns this
registry into the OpenAI function-calling schema the model actually sees, so
the schema can never drift from what `execute_tool` parses.

`_event_stream` hands the model this catalog and lets it decide whether and
which tool to call, backed by a real keyword search over runbooks/ and a
real (in-memory) service-state registry. What's fixed, and is the actual
safety boundary, is the gate: membership in APPROVAL_REQUIRED is the entire
policy, and execute_tool() is only ever reached for a gated tool from POST
/approve.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.schemas import (
    RestartServiceInput,
    RestartServiceOutput,
    SearchRunbookInput,
    SearchRunbookOutput,
)

logger = logging.getLogger(__name__)

# Tools whose side effects require a human approval gate before execution.
# Membership in this set is the entire safety policy: in the set -> behind the
# gate; out of it -> runs inline.
APPROVAL_REQUIRED = {"restart_service"}

# The real corpus search_runbook searches - see runbooks/*.md.
_RUNBOOK_DIR = Path(__file__).parent.parent / "runbooks"

# Function words carry no topic signal. Without this a question like "what is
# the capital of France" scores on "the" alone and every runbook looks relevant.
_STOPWORDS = frozenset({
    "the", "and", "for", "are", "was", "were", "its", "from", "this", "that",
    "with", "has", "have", "had", "not", "you", "your", "our", "their", "what",
    "when", "where", "why", "how", "who", "which", "into", "out", "off", "can",
    "could", "should", "would", "will", "just", "but", "all", "any", "some",
    "than", "then", "them", "there", "here", "been", "being", "does", "did",
    "done", "get", "got", "let", "about", "after", "before", "over", "under",
    "only", "also", "very", "much", "more", "most", "such", "each", "per", "via",
})

# A term matching the filename (in practice, the service) outranks a wide margin
# of incidental body mentions - it is a fixed bonus, not an override: billing-api.md must win a billing-api question even
# though logrotate.md discusses billing-api readiness in passing.
_TITLE_BONUS = 10


# ── Tool implementations ──────────────────────────────────────────────────────

def search_runbook(args: SearchRunbookInput) -> SearchRunbookOutput:
    """Real keyword search over the markdown files in runbooks/.

    Scores each file by how often the query/service words (>2 chars, stopwords
    removed) appear in it, case-insensitive, plus a large bonus when a term
    matches the filename - so the service's own runbook outranks one that merely
    mentions it. Returns the best match plus at most one more that is clearly
    relevant (score >= 2), so a coincidental word can't drag an unrelated runbook
    in as a citation. Zero hits is a valid result: a question sharing no content
    word with any runbook matches nothing.
    """
    terms = {
        t for t in f"{args.query} {args.service}".lower().split() if len(t) > 2
    } - _STOPWORDS
    scored: list[tuple[int, Path, str]] = []
    for path in sorted(_RUNBOOK_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        stem, body = path.stem.lower(), text.lower()
        score = sum(body.count(term) for term in terms)
        if any(term in stem for term in terms):
            score += _TITLE_BONUS
        if score:
            scored.append((score, path, text))
    scored.sort(key=lambda row: row[0], reverse=True)
    # Keep the strongest match, plus a second only if it scored at least 2 -
    # enough term hits to be more than an incidental mention. With stopwords
    # already filtered, that keeps an unrelated runbook out of the citations.
    kept = scored[:1] + [row for row in scored[1:] if row[0] >= 2]

    hits = []
    for _, path, text in kept[:2]:
        heading, _, rest = text.partition("\n")
        step = next((l for l in rest.splitlines() if l.strip().startswith("-")), heading)
        hits.append({
            "title": heading.lstrip("# ").strip(),
            "step": step.lstrip("- ").strip(),
            "source": f"runbooks/{path.name}",
        })
    return SearchRunbookOutput(success=True, service=args.service, query=args.query, hits=hits)


# Real, observable, in-memory state - not a log line. A restart persists
# within the process (restart_count, last_restarted), so calling it twice is
# visibly different from calling it once. No external system is involved
# (out of scope this week); the point is a real, mutating side effect.
_SERVICE_STATE: dict[str, dict[str, Any]] = {}


def restart_service(args: RestartServiceInput) -> RestartServiceOutput:
    """Side-effecting restart. Only reachable after approval (see APPROVAL_REQUIRED)."""
    state = _SERVICE_STATE.setdefault(args.service, {"restart_count": 0, "last_restarted": None})
    state["restart_count"] += 1
    state["last_restarted"] = datetime.now(timezone.utc).isoformat()
    logger.warning("restart_service EXECUTED for %s (count=%d)", args.service, state["restart_count"])
    return RestartServiceOutput(
        success=True, service=args.service, restarted=True,
        restart_count=state["restart_count"], last_restarted=state["last_restarted"],
    )


# ── Registry + dispatcher ──────────────────────────────────────────────────────

TOOLS: dict[str, dict[str, Any]] = {
    "search_runbook": {
        "input_model": SearchRunbookInput,
        "output_model": SearchRunbookOutput,
        "impl": search_runbook,
        "description": (
            "Search the internal runbook corpus for steps relevant to an ops issue. "
            "Call this before answering an ops question."
        ),
    },
    "restart_service": {
        "input_model": RestartServiceInput,
        "output_model": RestartServiceOutput,
        "impl": restart_service,
        "description": (
            "Restart a service. Side-effecting - always requires human approval "
            "before it runs. Only call this if a runbook step calls for a restart."
        ),
    },
}


def execute_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Parse args through the tool's input model, run it, dump the result.

    Always returns a dict - never raises. Bad/hallucinated args (unknown
    tool, failed Pydantic validation, impl exception) all return the same
    error envelope shape.
    """
    spec = TOOLS.get(name)
    if spec is None:
        logger.warning("Unknown tool: %s", name)
        return {"success": False, "error": "unknown_tool", "tool": name}
    try:
        parsed = spec["input_model"](**args)
        result = spec["impl"](parsed)
        # output_model is part of the registry contract, so use it: this catches
        # an impl whose return shape drifts from what the schema promises.
        spec["output_model"].model_validate(result.model_dump())
        return result.model_dump()
    except Exception as exc:  # noqa: BLE001 - dispatcher must never raise
        logger.exception("Tool %s failed", name)
        return {"success": False, "error": str(exc), "tool": name}


def tool_catalog_for_model() -> list[dict[str, Any]]:
    """The OpenAI function-calling schema, generated from TOOLS so it can
    never drift from what execute_tool() actually parses."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": spec["description"],
                "parameters": spec["input_model"].model_json_schema(),
            },
        }
        for name, spec in TOOLS.items()
    ]
