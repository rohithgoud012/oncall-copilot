"""Persists each call to a folder plus a SQLite index."""
from __future__ import annotations

import json
import secrets
import sqlite3
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .models import CallSession, CaseState, Segment

_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    call_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL,
    report_pending INTEGER NOT NULL DEFAULT 0,
    report_attempts INTEGER NOT NULL DEFAULT 0
)
"""
MAX_REPORT_ATTEMPTS = 3  # failed report generations before a call stops being retried


class CallStore:
    def __init__(self, data_dir: Path):
        self._dir = Path(data_dir)
        self._calls = self._dir / "calls"
        self._calls.mkdir(parents=True, exist_ok=True)
        self._db = self._dir / "calls.db"
        with self._connect() as con:
            con.execute(_SCHEMA)
            cols = {r[1] for r in con.execute("PRAGMA table_info(calls)")}
            if "report_attempts" not in cols:  # index created before the attempt cap
                con.execute("ALTER TABLE calls ADD COLUMN report_attempts INTEGER NOT NULL DEFAULT 0")

    def _connect(self) -> sqlite3.Connection:
        return _Conn(self._db)

    def _call_dir(self, call_id: str) -> Path:
        return self._calls / call_id

    def call_dir(self, call_id: str) -> Path:
        return self._call_dir(call_id)

    def _write_json(self, path: Path, obj) -> None:
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

    def new_call(self, ticket_context: str = "") -> CallSession:
        started = datetime.now()
        call_id = f"{started:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
        cs = CallSession(call_id=call_id, started_at=started, ticket_context=ticket_context)
        d = self._call_dir(call_id)
        d.mkdir(parents=True)
        self._write_json(
            d / "meta.json",
            {"call_id": call_id, "started_at": started.isoformat(), "ticket_context": ticket_context},
        )
        (d / "transcript.jsonl").touch()
        self.save_state(cs)
        with self._connect() as con:
            con.execute(
                "INSERT INTO calls (call_id, started_at, ended_at, status) VALUES (?, ?, NULL, 'active')",
                (call_id, started.isoformat()),
            )
        return cs

    def append_segment(self, cs: CallSession, seg: Segment) -> None:
        cs.segments.append(seg)
        line = json.dumps(asdict(seg), ensure_ascii=False)
        with open(self._call_dir(cs.call_id) / "transcript.jsonl", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save_state(self, cs: CallSession) -> None:
        self._write_json(self._call_dir(cs.call_id) / "state.json", cs.state.model_dump())

    def save_report(self, cs: CallSession, md: str, data: dict) -> None:
        d = self._call_dir(cs.call_id)
        (d / "report.md").write_text(md, encoding="utf-8")
        self._write_json(d / "report.json", data)
        meta_path = d / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if cs.ended_at is None and meta.get("ended_at"):
            cs.ended_at = datetime.fromisoformat(meta["ended_at"])
        if cs.ended_at is None:
            cs.ended_at = datetime.now()
        meta["ended_at"] = cs.ended_at.isoformat()
        self._write_json(meta_path, meta)
        with self._connect() as con:
            con.execute(
                "UPDATE calls SET ended_at = ?, status = 'reported', report_pending = 0 WHERE call_id = ?",
                (cs.ended_at.isoformat(), cs.call_id),
            )

    def mark_report_pending(self, call_id: str) -> None:
        meta_path = self._call_dir(call_id) / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not meta.get("ended_at"):
            meta["ended_at"] = datetime.now().isoformat()
            self._write_json(meta_path, meta)
        with self._connect() as con:
            con.execute(
                "UPDATE calls SET report_pending = 1, status = 'ended',"
                " ended_at = COALESCE(ended_at, ?) WHERE call_id = ?",
                (meta["ended_at"], call_id),
            )

    def record_report_failure(self, call_id: str) -> None:
        """Count a failed report generation; after MAX_REPORT_ATTEMPTS it is not retried."""
        self.mark_report_pending(call_id)
        with self._connect() as con:
            con.execute("UPDATE calls SET report_attempts = report_attempts + 1 WHERE call_id = ?",
                        (call_id,))

    def pending_reports(self) -> list[str]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT call_id FROM calls WHERE report_pending = 1 AND report_attempts < ?"
                " ORDER BY started_at, call_id", (MAX_REPORT_ATTEMPTS,)
            ).fetchall()
        return [r[0] for r in rows]

    def load(self, call_id: str) -> CallSession:
        d = self._call_dir(call_id)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        segments = []
        with open(d / "transcript.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    segments.append(Segment(**json.loads(line)))
        state = CaseState.model_validate_json((d / "state.json").read_text(encoding="utf-8"))
        ended = meta.get("ended_at")
        return CallSession(
            call_id=call_id,
            started_at=datetime.fromisoformat(meta["started_at"]),
            ticket_context=meta.get("ticket_context", ""),
            segments=segments,
            state=state,
            ended_at=datetime.fromisoformat(ended) if ended else None,
        )


class _Conn:
    """Context manager: commit on success, always close."""

    def __init__(self, path: Path):
        self._con = sqlite3.connect(path)

    def __enter__(self) -> sqlite3.Connection:
        return self._con

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type is None:
                self._con.commit()
            else:
                self._con.rollback()
        finally:
            self._con.close()
