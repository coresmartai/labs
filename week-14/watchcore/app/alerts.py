"""Quality drift - the nightly pass rate, remembered and alarmed on.

TASK 3. Gate at merge, monitor in production. The CI gate (``eval_gate.py``) checks
the golden-set pass rate before a deploy; the nightly batch eval checks the SAME
number, against the SAME ``EVAL_THRESHOLD``, after it. This module records every
nightly run and raises a ``quality_drift`` alert only when the last
``DRIFT_CONSECUTIVE_RUNS`` runs are all below the threshold - one bad night is
noise, two in a row is a page. Each alert carries the version triple, because step
one of the wrong-answer runbook is "what changed, and when?".
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from app.config import get_settings

_LOCK = threading.Lock()


def _connect() -> sqlite3.Connection:
    path = Path(get_settings().alerts_db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute(
        """CREATE TABLE IF NOT EXISTS eval_runs (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               ran_at REAL NOT NULL,
               pass_rate REAL NOT NULL,
               threshold REAL NOT NULL,
               prompt_version TEXT NOT NULL,
               model TEXT NOT NULL,
               git_sha TEXT NOT NULL)"""
    )
    return con


def version_triple() -> dict[str, str]:
    s = get_settings()
    return {"prompt_version": s.prompt_version, "model": s.openai_model,
            "git_sha": os.getenv("GIT_SHA", "dev-local")}


def record_eval_run(pass_rate: float, threshold: float) -> None:
    v = version_triple()
    with _LOCK:
        con = _connect()
        try:
            con.execute(
                "INSERT INTO eval_runs (ran_at, pass_rate, threshold, prompt_version, model, git_sha)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (time.time(), pass_rate, threshold, v["prompt_version"], v["model"], v["git_sha"]),
            )
            con.commit()
        finally:
            con.close()


def recent_runs(limit: int = 20) -> list[dict[str, Any]]:
    with _LOCK:
        con = _connect()
        con.row_factory = sqlite3.Row
        try:
            rows = con.execute(
                "SELECT ran_at, pass_rate, threshold, prompt_version, model, git_sha"
                " FROM eval_runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        finally:
            con.close()
    return [dict(r) for r in rows]


def active_alerts() -> list[dict[str, Any]]:
    """TODO(TASK 3): one quality_drift alert (severity "page", the runs, and
    version_triple()) iff the last DRIFT_CONSECUTIVE_RUNS runs are ALL below their
    threshold. Otherwise an empty list."""
    return []
