r"""The result backend - where a job's state, progress and result are written down.

    producer (POST /ingest) -> broker/queue -> worker -> RESULT BACKEND -> GET /jobs/{id}
                                                          ^^^^^^^^^^^^^^

Four parts make an async pipeline, and this file is the fourth. It is the part
people forget: a producer plus a worker with nowhere to record the outcome is not
an async pipeline, it is fire-and-forget. ``RESULT_BACKEND=none`` ships that exact
bug on purpose so you can watch a finished job poll "queued" forever.

Here the backend is **SQLite** - durable, stdlib, no infrastructure. In a Celery
deployment it is Redis (``result_backend=redis://…``); the seam below does not
change, and neither does any call site.

This file also owns the **document registry**, which is where idempotency lives:
``upsert_doc`` is keyed by a stable ``doc_id``, so re-running a half-finished
ingestion indexes nothing twice. ``insert_doc`` is the same operation without that
guarantee - the non-idempotent failure demo.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from app.config import get_settings

logger = logging.getLogger(__name__)

#: The only job fields a worker may write back.
_FIELDS = ("state", "progress", "attempts", "result", "error")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id      TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    payload     TEXT NOT NULL,
    state       TEXT NOT NULL,
    progress    INTEGER NOT NULL DEFAULT 0,
    attempts    INTEGER NOT NULL DEFAULT 0,
    result_json TEXT,
    error       TEXT,
    created_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    corpus TEXT NOT NULL,
    chunks INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_doc_id ON documents(doc_id);
"""


class JobStore(Protocol):
    """Everything the async pattern needs of a result backend, and nothing else."""

    def create(self, job_id: str, kind: str, payload: dict[str, Any]) -> None: ...
    def get(self, job_id: str) -> dict[str, Any] | None: ...
    def update(self, job_id: str, **fields: Any) -> None: ...
    def upsert_doc(self, doc_id: str, corpus: str, chunks: int) -> bool: ...
    def insert_doc(self, doc_id: str, corpus: str, chunks: int) -> bool: ...
    def counts(self) -> dict[str, int]: ...
    def dead_letters(self) -> list[dict[str, Any]]: ...
    def reset(self) -> None: ...


# ── SQLite (default) ──────────────────────────────────────────────────────────

def _loads_or_none(raw: str | None) -> Any:
    """A torn result_json must not 500 GET /jobs/{id} - the poll path the video is about."""
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("unreadable result_json; returning null")
        return None


class SQLiteJobStore:
    """Durable job store. One connection, guarded by a lock - workers are threads."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(self.path.parent) not in ("", "."):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            # Write-ahead logging + a relaxed fsync policy. Workers write a progress
            # update per document; with the default rollback journal every one of
            # those costs a full disk sync and the producer's INSERT queues behind
            # them. WAL lets the reader (GET /jobs/{id}) and the writer proceed
            # concurrently, which is what keeps the POST /ingest write off the hot path.
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def create(self, job_id: str, kind: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO jobs (job_id, kind, payload, state, progress, attempts, created_at)"
                " VALUES (?, ?, ?, 'queued', 0, 0, ?)",
                (job_id, kind, json.dumps(payload), time.time()),
            )
            self._conn.commit()

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT job_id, kind, state, progress, attempts, result_json, error"
                " FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "job_id": row["job_id"],
            "kind": row["kind"],
            "state": row["state"],
            "progress": row["progress"],
            "attempts": row["attempts"],
            "result": _loads_or_none(row["result_json"]),
            "error": row["error"],
        }

    def close(self) -> None:
        """Close the connection. Long-lived in a server; tests clear the cached store."""
        with self._lock:
            self._conn.close()

    def update(self, job_id: str, **fields: Any) -> None:
        sets, values = [], []
        for key, value in fields.items():
            if key not in _FIELDS:
                raise KeyError(f"unknown job field: {key}")
            if key == "result":
                sets.append("result_json = ?")
                values.append(json.dumps(value) if value is not None else None)
            else:
                sets.append(f"{key} = ?")
                values.append(value)
        if not sets:
            return
        values.append(job_id)
        with self._lock:
            self._conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE job_id = ?", values)
            self._conn.commit()

    def upsert_doc(self, doc_id: str, corpus: str, chunks: int) -> bool:
        """Upsert by stable doc_id. Returns True iff the document is NEW.

        This one method is where idempotency lives - and because it is SQLite, the
        guarantee survives a restart: re-ingesting yesterday's corpus indexes nothing.
        """
        with self._lock:
            existing = self._conn.execute(
                "SELECT row_id FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            if existing is None:
                self._conn.execute(
                    "INSERT INTO documents (doc_id, corpus, chunks) VALUES (?, ?, ?)",
                    (doc_id, corpus, chunks),
                )
            else:
                self._conn.execute(
                    "UPDATE documents SET corpus = ?, chunks = ? WHERE doc_id = ?",
                    (corpus, chunks, doc_id),
                )
            self._conn.commit()
        return existing is None

    def insert_doc(self, doc_id: str, corpus: str, chunks: int) -> bool:
        """Blind insert - no doc_id check. IDEMPOTENT_INGEST=false uses this.

        Every retry appends the documents it already indexed. The corpus doubles,
        retrieval starts returning the same chunk three times, and nothing errors.
        """
        with self._lock:
            self._conn.execute(
                "INSERT INTO documents (doc_id, corpus, chunks) VALUES (?, ?, ?)",
                (doc_id, corpus, chunks),
            )
            self._conn.commit()
        return True

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT state, COUNT(*) c FROM jobs GROUP BY state").fetchall()
            docs = self._conn.execute("SELECT COUNT(*) c FROM documents").fetchone()["c"]
        out = {r["state"]: r["c"] for r in rows}
        out["indexed_documents"] = docs
        return out

    def dead_letters(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT job_id, kind, attempts, error FROM jobs WHERE state = 'dead_letter'"
                " ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def reset(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM jobs")
            self._conn.execute("DELETE FROM documents")
            self._conn.commit()


# ── Null (the failure demo) ───────────────────────────────────────────────────

class NullJobStore:
    """Writes nowhere. RESULT_BACKEND=none is the lost-result bug, on purpose.

    The job really runs and really finishes - but nothing is recorded, so
    GET /jobs/{id} answers "queued, 0%" forever. This is the single most common
    way a first async pipeline is wrong, and it looks fine until someone polls.
    """

    def create(self, job_id: str, kind: str, payload: dict[str, Any]) -> None:
        return None

    def get(self, job_id: str) -> dict[str, Any] | None:
        return {
            "job_id": job_id, "kind": "unknown", "state": "queued",
            "progress": 0, "attempts": 0, "result": None, "error": None,
        }

    def update(self, job_id: str, **fields: Any) -> None:
        return None

    def upsert_doc(self, doc_id: str, corpus: str, chunks: int) -> bool:
        return True

    def insert_doc(self, doc_id: str, corpus: str, chunks: int) -> bool:
        return True

    def counts(self) -> dict[str, int]:
        return {"indexed_documents": 0}

    def dead_letters(self) -> list[dict[str, Any]]:
        return []

    def reset(self) -> None:
        return None


@lru_cache(maxsize=1)
def get_store() -> JobStore:
    """The process-wide result backend. Cached, so every module shares one handle."""
    s = get_settings()
    if s.result_backend == "none":
        logger.warning("result backend: NONE - job results are written nowhere (failure demo)")
        return NullJobStore()
    logger.info("result backend: sqlite at %s", s.job_db_path)
    return SQLiteJobStore(s.job_db_path)
