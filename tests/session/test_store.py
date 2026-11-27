import json
import sqlite3

from oncall_copilot.session.models import Segment
from oncall_copilot.session.store import CallStore


def _segs():
    return [
        Segment("client", 0.0, 1.5, "first"),
        Segment("engineer", 1.5, 3.0, "second"),
        Segment("client", 3.0, 4.0, "third"),
    ]


def test_append_is_jsonl_and_ordered(tmp_path):
    store = CallStore(tmp_path)
    cs = store.new_call("ticket 42")
    for s in _segs():
        store.append_segment(cs, s)
    path = tmp_path / "calls" / cs.call_id / "transcript.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert [json.loads(l)["text"] for l in lines] == ["first", "second", "third"]
    assert store.load(cs.call_id) == cs


def test_unicode_segment_roundtrip(tmp_path):
    store = CallStore(tmp_path)
    cs = store.new_call("Café “client” €")
    seg = Segment("client", 0.0, 1.0, "Renée said “prix” is 5€ — ok")
    store.append_segment(cs, seg)
    loaded = store.load(cs.call_id)
    assert loaded.segments == [seg]
    assert loaded.ticket_context == "Café “client” €"


def test_state_roundtrip(tmp_path):
    store = CallStore(tmp_path)
    cs = store.new_call()
    cs.state.facts.append("vpn down")
    cs.state.call_type = "network"
    store.save_state(cs)
    assert store.load(cs.call_id).state == cs.state


def test_pending_report_listed_then_cleared_by_save_report(tmp_path):
    store = CallStore(tmp_path)
    cs = store.new_call()
    store.mark_report_pending(cs.call_id)
    assert store.pending_reports() == [cs.call_id]
    store.save_report(cs, "# Report", {"k": "v"})
    assert store.pending_reports() == []
    d = tmp_path / "calls" / cs.call_id
    assert (d / "report.md").read_text(encoding="utf-8") == "# Report"
    assert store.load(cs.call_id).ended_at is not None
    status, ended = _row(tmp_path, cs.call_id)
    assert status == "reported" and ended is not None


def test_index_row_created(tmp_path):
    store = CallStore(tmp_path)
    cs = store.new_call()
    con = sqlite3.connect(tmp_path / "calls.db")
    row = con.execute(
        "SELECT call_id, started_at, ended_at, status FROM calls"
    ).fetchall()
    con.close()
    assert len(row) == 1
    assert row[0][0] == cs.call_id
    assert row[0][1] == cs.started_at.isoformat()
    assert row[0][2] is None
    assert row[0][3] == "active"


def _row(tmp_path, call_id):
    con = sqlite3.connect(tmp_path / "calls.db")
    try:
        return con.execute(
            "SELECT status, ended_at FROM calls WHERE call_id = ?", (call_id,)
        ).fetchone()
    finally:
        con.close()


def test_ended_at_set_by_mark_pending_and_preserved_by_save_report(tmp_path):
    store = CallStore(tmp_path)
    cs = store.new_call()
    store.mark_report_pending(cs.call_id)
    status, ended = _row(tmp_path, cs.call_id)
    assert status == "ended" and ended is not None
    # simulate crash recovery: fresh store, loaded session
    recovered = CallStore(tmp_path).load(cs.call_id)
    assert recovered.ended_at is not None
    assert recovered.ended_at.isoformat() == ended
    store.save_report(recovered, "# R", {})
    status, ended_after = _row(tmp_path, cs.call_id)
    assert status == "reported"
    assert ended_after == ended
    assert store.load(cs.call_id).ended_at.isoformat() == ended
    # a stale in-memory session (ended_at None) must not overwrite either
    store.save_report(cs, "# R", {})
    assert _row(tmp_path, cs.call_id)[1] == ended


def test_report_attempts_capped(tmp_path):
    store = CallStore(tmp_path)
    cs = store.new_call()
    store.mark_report_pending(cs.call_id)
    for _ in range(2):
        store.record_report_failure(cs.call_id)
        assert store.pending_reports() == [cs.call_id]
    store.record_report_failure(cs.call_id)  # third failed attempt: stop retrying
    assert store.pending_reports() == []
    store.mark_report_pending(cs.call_id)  # e.g. the post-call view re-queues it
    assert store.pending_reports() == []


def test_old_index_without_attempts_column_is_migrated(tmp_path):
    import sqlite3
    con = sqlite3.connect(tmp_path / "calls.db")
    con.execute("CREATE TABLE calls (call_id TEXT PRIMARY KEY, started_at TEXT NOT NULL,"
                " ended_at TEXT, status TEXT NOT NULL, report_pending INTEGER NOT NULL DEFAULT 0)")
    con.execute("INSERT INTO calls VALUES ('old', '2026-01-01T00:00:00', NULL, 'ended', 1)")
    con.commit()
    con.close()
    store = CallStore(tmp_path)
    (tmp_path / "calls" / "old").mkdir()
    (tmp_path / "calls" / "old" / "meta.json").write_text(
        json.dumps({"call_id": "old", "started_at": "2026-01-01T00:00:00"}), encoding="utf-8")
    assert store.pending_reports() == ["old"]
    store.record_report_failure("old")
    assert store.pending_reports() == ["old"]
