"""Tool registry + dispatcher for PRCopilot.

Four tools, each a {input_model, output_model, impl, description} entry in
TOOLS. Three are read-only and run inline: list_changed_files, read_diff and
read_file. One, post_review_comment, is side-effecting and must pass the
approval gate before execute_tool is ever called for it (see app/main.py).
tool_catalog_for_model() turns the registry into the OpenAI function-calling
schema, so the schema the model sees can never drift from what execute_tool
parses. Membership in APPROVAL_REQUIRED is the entire gating policy.
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any

from app.schemas import (
    ListChangedFilesInput,
    ListChangedFilesOutput,
    PostReviewCommentInput,
    PostReviewCommentOutput,
    ReadDiffInput,
    ReadDiffOutput,
    ReadFileInput,
    ReadFileOutput,
)

logger = logging.getLogger(__name__)

APPROVAL_REQUIRED = {"post_review_comment"}

_PR_DIR = Path(__file__).parent.parent / "pr"
_PR_META = _PR_DIR / "PR-142.json"
_PR_DIFF = _PR_DIR / "PR-142.diff"
# The head snapshot of the repository the PR targets. read_file must never
# read anything outside this directory (TASK 1).
REPO_DIR = (_PR_DIR / "repo").resolve()
MAX_FILE_LINES = 200

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_diff(text: str) -> dict[str, list[dict[str, Any]]]:
    """Parse a unified diff into {path: [hunk, ...]}.

    Each hunk carries the line range it covers in the NEW file and the lines it
    adds, which is what a line-anchored citation needs. Removed lines are kept in
    `text` for context but have no new-file line number.
    """
    files: dict[str, list[dict[str, Any]]] = {}
    path: str | None = None
    hunk: dict[str, Any] | None = None
    new_line = 0
    for raw in text.splitlines():
        if raw.startswith("+++ "):
            target = raw[4:].strip()
            path = target[2:] if target.startswith("b/") else target
            files.setdefault(path, [])
            hunk = None
            continue
        if raw.startswith("--- ") or raw.startswith("diff --git"):
            continue
        m = _HUNK.match(raw)
        if m and path is not None:
            start = int(m.group(3))
            hunk = {"path": path, "start_line": start, "end_line": start, "added": [], "text": raw}
            files[path].append(hunk)
            new_line = start
            continue
        if hunk is None:
            continue
        hunk["text"] += "\n" + raw
        if raw.startswith("+"):
            hunk["added"].append({"line": new_line, "code": raw[1:]})
            hunk["end_line"] = new_line
            new_line += 1
        elif raw.startswith("-"):
            pass
        else:
            hunk["end_line"] = new_line
            new_line += 1
    return files


def _diff() -> dict[str, list[dict[str, Any]]]:
    return parse_diff(_PR_DIFF.read_text(encoding="utf-8"))


# ── Tool implementations ──────────────────────────────────────────────────────

def list_changed_files(_: ListChangedFilesInput) -> ListChangedFilesOutput:
    meta = json.loads(_PR_META.read_text(encoding="utf-8"))
    files = []
    for path, hunks in _diff().items():
        added = sum(len(h["added"]) for h in hunks)
        removed = sum(h["text"].count("\n-") for h in hunks)
        files.append({"path": path, "additions": added, "deletions": removed})
    return ListChangedFilesOutput(success=True, pr_number=meta["number"], title=meta["title"], files=files)


def read_diff(args: ReadDiffInput) -> ReadDiffOutput:
    """Hunks for one changed file. Safe by construction: it only looks paths up
    in the parsed diff, it never touches the filesystem with them."""
    hunks = _diff().get(args.path, [])
    return ReadDiffOutput(success=True, path=args.path, hunks=hunks)


def read_file(args: ReadFileInput) -> ReadFileOutput:
    """Context lines from the head snapshot of the PR."""
    # TODO(TASK 1): this trusts the model's path. "../PR-142.json", "/etc/passwd"
    # and "app/../../../app/main.py" all escape pr/repo/. Resolve the path, refuse
    # anything absolute, containing "..", or resolving outside REPO_DIR, and
    # raise ValueError so execute_tool returns an error envelope.
    target = REPO_DIR / args.path
    start = args.start_line
    end = min(args.end_line, start + MAX_FILE_LINES - 1)
    if end < start:
        raise ValueError("end_line must not be before start_line")
    all_lines = target.read_text(encoding="utf-8").splitlines()
    lines = all_lines[start - 1:end]
    return ReadFileOutput(success=True, path=args.path, start_line=start,
                          end_line=start + len(lines) - 1 if lines else start, lines=lines)


# Real, observable, in-memory state: the comments "posted" to the PR.
_POSTED: list[dict[str, Any]] = []


def post_review_comment(args: PostReviewCommentInput) -> PostReviewCommentOutput:
    """Side-effecting. Only reachable after approval (see APPROVAL_REQUIRED)."""
    comment_id = uuid.uuid4().hex[:8]
    _POSTED.append({"id": comment_id, "path": args.path, "line": args.line, "body": args.body})
    logger.warning("post_review_comment EXECUTED on %s:%d (total=%d)", args.path, args.line, len(_POSTED))
    return PostReviewCommentOutput(success=True, comment_id=comment_id, path=args.path, line=args.line,
                                   posted=True, comments_on_pr=len(_POSTED))


# ── Registry + dispatcher ──────────────────────────────────────────────────────

TOOLS: dict[str, dict[str, Any]] = {
    "list_changed_files": {
        "input_model": ListChangedFilesInput, "output_model": ListChangedFilesOutput, "impl": list_changed_files,
        "description": "List the files this pull request changes. Call this first.",
    },
    "read_diff": {
        "input_model": ReadDiffInput, "output_model": ReadDiffOutput, "impl": read_diff,
        "description": "Read the diff hunks for one changed file. Cite what you find with [n] markers.",
    },
    "read_file": {
        "input_model": ReadFileInput, "output_model": ReadFileOutput, "impl": read_file,
        "description": "Read surrounding lines of a file in the repository, for context around a change.",
    },
    "post_review_comment": {
        "input_model": PostReviewCommentInput, "output_model": PostReviewCommentOutput, "impl": post_review_comment,
        "description": ("Post one review comment on a changed line. Side-effecting - always requires human "
                        "approval before it runs. Propose it only for a concrete problem you can cite."),
    },
}


def execute_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Parse args through the tool's input model, run it, dump the result.

    Always returns a dict - never raises. Unknown tool, failed validation and an
    impl exception all return the same error envelope shape.
    """
    spec = TOOLS.get(name)
    if spec is None:
        logger.warning("Unknown tool: %s", name)
        return {"success": False, "error": "unknown_tool", "tool": name}
    try:
        parsed = spec["input_model"](**args)
        result = spec["impl"](parsed)
        spec["output_model"].model_validate(result.model_dump())
        return result.model_dump()
    except Exception as exc:  # noqa: BLE001 - dispatcher must never raise
        logger.warning("Tool %s failed: %s", name, exc)
        return {"success": False, "error": str(exc), "tool": name}


def tool_catalog_for_model() -> list[dict[str, Any]]:
    return [
        {"type": "function",
         "function": {"name": name, "description": spec["description"],
                      "parameters": spec["input_model"].model_json_schema()}}
        for name, spec in TOOLS.items()
    ]
