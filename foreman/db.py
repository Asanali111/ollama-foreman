"""SQLite-backed job + telemetry store.

Connection-per-operation keeps it thread-safe with zero locking ceremony — the
worker loop, the SSE pollers, and the HTTP handlers all touch the DB from
different threads/tasks. WAL mode lets readers and the single writer coexist.

All durations from Ollama are nanoseconds (as returned); we store them raw and
derive human numbers at read time.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    type                 TEXT    NOT NULL DEFAULT 'prompt',
    status               TEXT    NOT NULL DEFAULT 'queued',  -- queued|running|done|error
    model                TEXT,
    input                TEXT    NOT NULL DEFAULT '{}',       -- JSON
    params               TEXT    NOT NULL DEFAULT '{}',       -- JSON
    think                INTEGER,                              -- requested think flag (NULL = auto)
    -- outputs
    answer               TEXT,                                 -- post-think content
    thinking             TEXT,                                 -- reasoning text (if any)
    error                TEXT,
    -- authoritative telemetry (from Ollama final chunk)
    prompt_eval_count    INTEGER,
    prompt_eval_duration INTEGER,
    eval_count           INTEGER,
    eval_duration        INTEGER,
    total_duration       INTEGER,
    load_duration        INTEGER,
    tokens_per_sec       REAL,                                 -- eval_count / (eval_duration/1e9)
    -- phase split (approximate: counted by stream chunk, not exact tokens)
    think_chunks         INTEGER DEFAULT 0,
    answer_chunks        INTEGER DEFAULT 0,
    -- lifecycle
    created_at           REAL    NOT NULL,
    started_at           REAL,
    finished_at          REAL
);
CREATE INDEX IF NOT EXISTS idx_jobs_status  ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at);
"""


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DB_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_db() -> None:
    Path(config.DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    with _connect() as conn:
        conn.executescript(SCHEMA)
        # Any job left 'running' from a previous crash is re-queued at boot.
        conn.execute(
            "UPDATE jobs SET status='queued', started_at=NULL WHERE status='running'"
        )


def enqueue(
    *,
    job_type: str,
    text_input: dict[str, Any],
    params: Optional[dict[str, Any]] = None,
    model: Optional[str] = None,
    think: Optional[bool] = None,
) -> int:
    with _connect() as conn:
        cur = conn.execute(
            """INSERT INTO jobs (type, status, model, input, params, think, created_at)
               VALUES (?, 'queued', ?, ?, ?, ?, ?)""",
            (
                job_type,
                model,
                json.dumps(text_input),
                json.dumps(params or {}),
                None if think is None else int(think),
                time.time(),
            ),
        )
        return int(cur.lastrowid)


def claim_next() -> Optional[dict[str, Any]]:
    """Atomically move the oldest queued job to 'running' and return it."""
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT * FROM jobs WHERE status='queued' ORDER BY id ASC LIMIT 1"
        ).fetchone()
        if row is None:
            conn.execute("COMMIT")
            return None
        now = time.time()
        conn.execute(
            "UPDATE jobs SET status='running', started_at=? WHERE id=?",
            (now, row["id"]),
        )
        conn.execute("COMMIT")
        claimed = _row_to_dict(row)  # row reflects pre-update state; sync it
        claimed["status"] = "running"
        claimed["started_at"] = now
        return claimed


def finish_ok(job_id: int, *, answer: str, thinking: str, model: str, stats: dict[str, Any],
              think_chunks: int, answer_chunks: int) -> None:
    eval_count = stats.get("eval_count") or 0
    eval_duration = stats.get("eval_duration") or 0
    tps = (eval_count / (eval_duration / 1e9)) if eval_duration else None
    with _connect() as conn:
        conn.execute(
            """UPDATE jobs SET status='done', model=?, answer=?, thinking=?,
                   prompt_eval_count=?, prompt_eval_duration=?,
                   eval_count=?, eval_duration=?, total_duration=?, load_duration=?,
                   tokens_per_sec=?, think_chunks=?, answer_chunks=?, finished_at=?
               WHERE id=?""",
            (
                model, answer, thinking,
                stats.get("prompt_eval_count"), stats.get("prompt_eval_duration"),
                eval_count, eval_duration, stats.get("total_duration"),
                stats.get("load_duration"), tps, think_chunks, answer_chunks,
                time.time(), job_id,
            ),
        )


def finish_err(job_id: int, error: str) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE jobs SET status='error', error=?, finished_at=? WHERE id=?",
            (error, time.time(), job_id),
        )


def get_job(job_id: int) -> Optional[dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return _row_to_dict(row) if row else None


def list_jobs(limit: int = 50) -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


def queue_depth() -> int:
    with _connect() as conn:
        return int(conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE status='queued'"
        ).fetchone()[0])


def stats() -> dict[str, Any]:
    with _connect() as conn:
        agg = conn.execute(
            """SELECT
                   COUNT(*)                              AS total,
                   SUM(status='done')                    AS done,
                   SUM(status='error')                   AS errored,
                   SUM(status='queued')                  AS queued,
                   SUM(status='running')                 AS running,
                   AVG(tokens_per_sec)                   AS avg_tps,
                   MAX(tokens_per_sec)                   AS max_tps,
                   SUM(eval_count)                       AS total_tokens
               FROM jobs"""
        ).fetchone()
        by_type = conn.execute(
            """SELECT type, COUNT(*) n, AVG(tokens_per_sec) avg_tps
               FROM jobs WHERE status='done' GROUP BY type"""
        ).fetchall()
        out = dict(agg)
        out["by_type"] = [dict(r) for r in by_type]
        return out


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for k in ("input", "params"):
        try:
            d[k] = json.loads(d[k]) if d.get(k) else {}
        except (json.JSONDecodeError, TypeError):
            d[k] = {}
    if d.get("think") is not None:
        d["think"] = bool(d["think"])
    return d
