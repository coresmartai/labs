"""The feedback loop: store ratings, corrections and approval decisions, and bridge them to offline eval.

This module is the heart of Week 13. A thumbs-up/down or a correction is *online*
eval - a live signal from a real user. On a thumbs-down or a correction we also
write an *offline* eval case: a BreakRAG-shaped record appended to
`eval_signals.jsonl`. That file is exactly what the BreakRAG harness from earlier
weeks ingests as new golden cases. One disagreeing user becomes a regression test.

Storage is stdlib sqlite3 - no ORM, no service. The lesson is the loop, not the
framework.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
from pathlib import Path

from app.config import get_settings
from app.schemas import EvalSignal, Feedback, Metrics, PendingAction

logger = logging.getLogger(__name__)


def _db_path() -> Path:
    return Path(get_settings().feedback_db_path)


def init_db() -> None:
    """Create the feedback table if it does not exist. Idempotent."""
    con = sqlite3.connect(_db_path())
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id  TEXT NOT NULL,
                question    TEXT NOT NULL,
                answer      TEXT NOT NULL,
                rating      TEXT NOT NULL,
                correction  TEXT,
                created_at  TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        # TODO(TASK 5): a `decisions` table (action_id, tool, args, decision,
        # reason, created_at) so a denial rate can be computed.
        con.commit()
    finally:
        con.close()
    logger.info("feedback db ready at %s", _db_path())


def store_feedback(fb: Feedback) -> tuple[int, bool]:
    """Insert one feedback row. Returns (feedback_id, eval_signal_queued).

    A thumbs-down or any correction also queues an offline eval signal.
    """
    con = sqlite3.connect(_db_path())
    try:
        cur = con.execute(
            "INSERT INTO feedback (message_id, question, answer, rating, correction) "
            "VALUES (?, ?, ?, ?, ?)",
            (fb.message_id, fb.question, fb.answer, fb.rating, fb.correction),
        )
        con.commit()
        feedback_id = int(cur.lastrowid)
    finally:
        con.close()

    # Not atomic, and deliberately so: the row is committed above before the
    # signal is appended below, so a failed append leaves a row with no signal.
    # Swapping the order only moves the window - a failed commit would then
    # leave a signal with no row, which is worse for the offline set. A real
    # system would write both behind one transaction (outbox table) instead.
    queued = False
    if fb.rating == "down" or fb.correction:
        _write_eval_signal(fb)
        queued = True
        logger.info("eval signal queued for message_id=%s", fb.message_id)

    return feedback_id, queued


def _write_eval_signal(fb: Feedback) -> None:
    """Append a BreakRAG-shaped golden case to eval_signals.jsonl."""
    markers = sorted(set(re.findall(r"\[\d+\]", fb.answer)))
    signal = EvalSignal(
        message_id=fb.message_id,
        question=fb.question,
        answer=fb.answer,
        correction=fb.correction,
        citations=markers,
    )
    path = Path(get_settings().eval_signals_path)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(signal.model_dump()) + "\n")


def recent_feedback(limit: int = 20) -> list[dict]:
    """Most recent feedback rows, newest first (the read-only DB window)."""
    con = sqlite3.connect(_db_path())
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT id, message_id, rating, correction, created_at "
            "FROM feedback ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    finally:
        con.close()
    return [dict(r) for r in rows]


def read_eval_signals(limit: int = 20) -> list[dict]:
    """The queued offline eval cases - proof the loop reached BreakRAG."""
    path = Path(get_settings().eval_signals_path)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    out: list[dict] = []
    for ln in lines[-limit:]:
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            # The append above is not atomic, so a killed process can leave a
            # partial line. Skip it: the offline set should degrade, not vanish
            # behind a 500 that also breaks the loop counters.
            logger.warning("skipping malformed eval signal line")
    return out


# ── TASK 5: approval decisions are feedback too ────────────────────────────────

def record_decision(action: PendingAction, decision: str, reason: str | None) -> bool:
    """Store one approval decision. Return True when it queued an eval signal.

    TODO(TASK 5): insert the row. A denial WITH a reason also appends an
    EvalSignal to eval_signals.jsonl with origin "prcopilot_denial":
    question = action.reason, answer = f"{tool}({json args})", correction = reason.
    """
    raise NotImplementedError("TASK 5")


def metrics() -> Metrics:
    """TODO(TASK 5): lifetime totals from both tables. A rate over zero rows is 0.0."""
    raise NotImplementedError("TASK 5")
