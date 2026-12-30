"""Every run and every agent step is saved to SQLite, so any result can be inspected
and explained later (and shown in the UI as a trace)."""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, created TEXT, request TEXT, llm TEXT,
    status TEXT, result TEXT
);
CREATE TABLE IF NOT EXISTS steps (
    run_id TEXT, seq INTEGER, state TEXT, status TEXT,
    duration_ms INTEGER, detail TEXT, PRIMARY KEY (run_id, seq)
);
"""


def _json(obj) -> str:
    return json.dumps(obj, default=str)


class TraceStore:
    def __init__(self, path: str = ":memory:", echo: bool = False, listeners=None):
        self.echo = echo                       # print each step as it finishes (CLI)
        self.listeners = list(listeners or [])  # called as each step finishes (web UI)
        self.conn = sqlite3.connect(path)
        self.conn.executescript(SCHEMA)
        self._seq: dict[str, int] = {}

    def start_run(self, request: str, llm_name: str) -> str:
        run_id = uuid.uuid4().hex[:12]
        self.conn.execute("INSERT INTO runs VALUES (?,?,?,?,?,?)",
                          (run_id, datetime.now(timezone.utc).isoformat(), request,
                           llm_name, "running", None))
        self.conn.commit()
        self._seq[run_id] = 0
        return run_id

    def log(self, run_id: str, state: str, status: str, detail: dict,
            duration_ms: int = 0) -> None:
        self._seq[run_id] += 1
        self.conn.execute("INSERT INTO steps VALUES (?,?,?,?,?,?)",
                          (run_id, self._seq[run_id], state, status, duration_ms,
                           _json(detail)))
        self.conn.commit()
        if self.echo:
            print(f"  [{datetime.now():%H:%M:%S}] {state:<14} {status:<6} {duration_ms:>7} ms",
                  flush=True)
        for listener in self.listeners:
            try:
                listener(state, status, duration_ms, detail)
            except Exception:                  # a display problem must never break a run
                pass

    @contextmanager
    def step(self, run_id: str, state: str):
        """Time a step and log it. Set fields on the yielded dict to record details."""
        detail: dict = {}
        t0 = time.perf_counter()
        try:
            yield detail
        except Exception as e:
            self.log(run_id, state, "error", detail | {"error": str(e)},
                     int((time.perf_counter() - t0) * 1000))
            raise
        self.log(run_id, state, detail.pop("_status", "ok"), detail,
                 int((time.perf_counter() - t0) * 1000))

    def finish_run(self, run_id: str, status: str, result: dict) -> None:
        self.conn.execute("UPDATE runs SET status=?, result=? WHERE run_id=?",
                          (status, _json(result), run_id))
        self.conn.commit()

    def steps(self, run_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT seq, state, status, duration_ms, detail FROM steps "
            "WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
        return [{"seq": s, "state": st, "status": status, "duration_ms": d,
                 "detail": json.loads(det)} for s, st, status, d, det in rows]

    def recent_runs(self, limit: int = 20) -> list[dict]:
        rows = self.conn.execute(
            "SELECT run_id, created, request, status FROM runs "
            "ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        return [dict(zip(("run_id", "created", "request", "status"), r)) for r in rows]
