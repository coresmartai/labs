"""Durable store for PendingAction - SQLite, stdlib only.

The approval gate's pause can last minutes or hours, and in that window your process WILL
restart: a deploy, a crash, a scale-down. If the paused action lives in a dict, the incident
dies with the process and the approval that arrives afterwards has nothing to resume. So the
action goes to a table.

Two design points worth the cursor:

  * A fingerprint is **UNIQUE among OPEN actions, at the database level** - a partial unique
    index over `accepted`, `pending`, `approved` and `execution_failed`. While an incident is
    open, a repeat of its alert is the same incident; once it is decided (executed, rejected,
    diagnosis_failed, undone), the same alert firing again is a new incident and opens a new
    action. (`execution_failed` counts as
    open: the remediation did not happen, so the incident is not over.) The guarantee is not a
    best-effort check in Python that two concurrent requests can race past - it is a constraint
    the DB enforces.
  * `create()` is the only INSERT, and its `ON CONFLICT ... DO NOTHING` IS the dedupe decision:
    a duplicate returns False (an expected event under a flapping monitor, never a 500), and
    exactly one of any number of concurrent deliveries gets True.

Stdlib `sqlite3`, no ORM, no new dependency. In production this is the same shape against
Postgres - the table does not change.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from datetime import datetime, timezone
from typing import Callable

from app.config import get_settings
from app.schemas import PendingAction

logger = logging.getLogger(__name__)

# The statuses of an open incident - the ones a repeat alert is deduped against. Every SQL
# statement below takes its list from here: SQLite matches an ON CONFLICT target to a partial
# index only when the target repeats the index's WHERE clause, so the two must never drift.
OPEN_STATUSES = ("accepted", "pending", "approved", "execution_failed")
_OPEN = "status IN (" + ", ".join(f"'{s}'" for s in OPEN_STATUSES) + ")"

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS pending_actions (
    id           TEXT PRIMARY KEY,
    fingerprint  TEXT NOT NULL,
    status       TEXT NOT NULL,
    payload      TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_open_fingerprint ON pending_actions(fingerprint)
    WHERE {_OPEN};
"""

# TODO(TASK 1): a table of seen event ids, so a replayed delivery is recognised - even after
# a restart.

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None
_conn_path: str | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    """One cached connection per DB path.

    `check_same_thread=False` because FastAPI's BackgroundTasks runs the diagnosis job on a
    worker thread, not the request thread. One connection, every statement under `_lock`:
    SQLite allows one writer at a time per database file anyway, so a pool of connections
    would add moving parts without adding write throughput. The check-and-open runs under
    the same lock, so two first calls on two threads cannot open two connections, and a store
    moved to a new path closes the old connection rather than leaking it.
    """
    global _conn, _conn_path
    path = get_settings().db_path
    with _lock:
        if _conn is None or _conn_path != path:
            if _conn is not None:
                _conn.close()
            _conn = sqlite3.connect(path, check_same_thread=False)
            _conn.row_factory = sqlite3.Row
            _conn_path = path
            _conn.executescript(_SCHEMA)
            _conn.commit()
            logger.info("sqlite store opened at %s", path)
        return _conn


def init_db() -> None:
    """Idempotent - create the table if it is not there. Called at app startup.

    The path comes from `settings.db_path`, so pointing the store somewhere else (a temp file
    in the test suite) is an env var, never an argument threaded through the call stack.
    """
    _connect()


def reset_connection() -> None:
    """Close the cached connection - the next call re-opens it (the restart, simulated)."""
    global _conn, _conn_path
    with _lock:
        if _conn is not None:
            _conn.close()
        _conn = None
        _conn_path = None


def create(action: PendingAction) -> bool:
    """INSERT a new action unless an OPEN action has its fingerprint. True if THIS call created it.

    The database makes the dedupe decision - `ON CONFLICT ... DO NOTHING` against the partial
    unique index - so two concurrent deliveries of one alert cannot both come away believing
    they created it.
    """
    conn = _connect()
    with _lock:
        cur = conn.execute(
            f"""INSERT INTO pending_actions
                   (id, fingerprint, status, payload, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(fingerprint) WHERE {_OPEN} DO NOTHING""",
            (action.id, action.fingerprint, action.status,
             action.model_dump_json(), _now(), _now()),
        )
        conn.commit()
    if cur.rowcount == 0:
        logger.warning("fingerprint %s is already open - action %s not created",
                       action.fingerprint, action.id)
        return False
    return True


def save(action: PendingAction) -> None:
    """Write a state change to an action `create()` already stored."""
    conn = _connect()
    with _lock:
        conn.execute(
            "UPDATE pending_actions SET status = ?, payload = ?, updated_at = ? WHERE id = ?",
            (action.status, action.model_dump_json(), _now(), action.id),
        )
        conn.commit()


def update(action_id: str,
           mutate: Callable[[PendingAction], bool]) -> tuple[PendingAction | None, bool]:
    """Read one action, let `mutate` change it, write it back - as ONE transaction.

    `mutate` gets the action exactly as stored and returns True to write its changes, or False to
    leave the row alone (it must decide from the stored state before changing anything, and must
    not call back into the store). Returns `(action, written)`, or `(None, False)` for an unknown
    id.

    `BEGIN IMMEDIATE` takes SQLite's write lock before the read, so no other writer - another
    thread, or another process on the same file - can change the row between the read and the
    write. That is what makes a claim ("pending -> approved") win exactly once, and why an
    escalation and a diagnosis landing at the same moment cannot overwrite each other.
    """
    conn = _connect()
    with _lock:
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                "SELECT payload FROM pending_actions WHERE id = ?", (action_id,)).fetchone()
            if row is None:
                conn.rollback()
                return None, False
            action = _row_to_action(row)
            if not mutate(action):
                conn.rollback()
                return action, False
            conn.execute(
                "UPDATE pending_actions SET status = ?, payload = ?, updated_at = ? WHERE id = ?",
                (action.status, action.model_dump_json(), _now(), action.id),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    return action, True


def _row_to_action(row: sqlite3.Row) -> PendingAction:
    return PendingAction.model_validate_json(row["payload"])


def get(action_id: str) -> PendingAction | None:
    conn = _connect()
    with _lock:
        row = conn.execute(
            "SELECT payload FROM pending_actions WHERE id = ?", (action_id,)).fetchone()
    return _row_to_action(row) if row else None


def get_open_by_fingerprint(fp: str) -> PendingAction | None:
    """The open action for this fingerprint - at most one exists (the partial unique index)."""
    conn = _connect()
    with _lock:
        row = conn.execute(
            f"SELECT payload FROM pending_actions WHERE fingerprint = ? AND {_OPEN}",
            (fp,)).fetchone()
    return _row_to_action(row) if row else None


def list_with_status(*statuses: str) -> list[PendingAction]:
    """Every action in one of `statuses`, in arrival order - what startup recovery scans."""
    conn = _connect()
    marks = ", ".join("?" for _ in statuses)
    with _lock:
        rows = conn.execute(
            f"SELECT payload FROM pending_actions WHERE status IN ({marks}) ORDER BY rowid",
            statuses).fetchall()
    return [_row_to_action(r) for r in rows]


def list_all() -> list[PendingAction]:
    conn = _connect()
    with _lock:
        rows = conn.execute(
            "SELECT payload FROM pending_actions ORDER BY rowid").fetchall()   # insertion order
    return [_row_to_action(r) for r in rows]


def reset() -> None:
    """Test/ops helper - empty the tables (the data goes, the schema stays)."""
    conn = _connect()
    with _lock:
        conn.execute("DELETE FROM pending_actions")
        conn.commit()


def claim_event(event_id: str, now: float | None = None) -> str | None:
    """TODO(TASK 1): record a delivery's event id. Return None if this call recorded it first
    (the delivery is new); otherwise the action id it led to ('' if not known yet). Keep ids
    for 2 x webhook_tolerance_s, in SQLite, so a restart does not forget them."""
    return None


def attach_event(event_id: str, action_id: str) -> None:
    """TODO(TASK 1): remember which action a delivery led to."""
