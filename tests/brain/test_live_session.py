import time

import pytest

from oncall_copilot.brain.claude_cli import ClaudeCli, LiveSession
from oncall_copilot.brain.usage import UsageLog
from oncall_copilot.config import StageCfg

from .conftest import read_jsonl

LIVE = StageCfg("haiku", "low", 30)


def p_calls(argv_log):
    return [e for e in read_jsonl(argv_log) if "-p" in e["argv"]]


def test_two_turns_one_process(set_mode, make_cli, argv_log):
    set_mode('json:{"chg":0}')
    s = LiveSession(make_cli(), system="S", stage=LIVE)
    s.start()
    try:
        assert s.send("C: hello").ok and s.send("C: more").ok
        assert s.turns == 2 and len(p_calls(argv_log)) == 1
    finally:
        s.close()


def test_stream_flags(make_cli, argv_log):
    s = LiveSession(make_cli(), system="S", stage=LIVE)
    s.start()
    try:
        assert s.send("x").ok
    finally:
        s.close()
    argv = p_calls(argv_log)[0]["argv"]
    assert argv[argv.index("--input-format") + 1] == "stream-json"
    assert argv[argv.index("--output-format") + 1] == "stream-json"
    assert "--verbose" in argv and "--bare" not in argv
    for flag in ["--tools", "--strict-mcp-config", "--setting-sources", "--disable-slash-commands",
                 "--no-session-persistence", "--system-prompt-file", "--effort"]:
        assert flag in argv
    assert argv[argv.index("--tools") + 1] == ""


def test_unicode_and_multiline_roundtrip(make_cli):
    text = "Zoë paid €40 — “urgent”\nline2"
    s = LiveSession(make_cli(), system="S", stage=LIVE)
    s.start()
    try:
        r = s.send(text)
        assert r.ok and r.text == text
        assert r.usage.input_tokens == 11 and r.usage.thinking_tokens == 4
    finally:
        s.close()


def test_dead_process_reports_error(set_mode, make_cli):
    set_mode("die_after:1")
    s = LiveSession(make_cli(), system="S", stage=LIVE)
    s.start()
    try:
        assert s.send("a").ok
        r = s.send("b")
        assert not r.ok and r.error_kind and not s.alive
    finally:
        s.close()


def test_close_kills_tree(make_cli):
    s = LiveSession(make_cli(), system="S", stage=LIVE)
    s.start()
    proc = s._proc
    assert s.alive and proc.poll() is None
    s.close()
    assert proc.poll() is not None and not s.alive


def test_each_turn_logged(make_cli, usage_path):
    s = LiveSession(make_cli(), system="S", stage=LIVE)
    s.start()
    try:
        s.send("a")
        s.send("b")
    finally:
        s.close()
    rows = read_jsonl(usage_path)
    assert len(rows) == 2 and all(r["purpose"] == "live" for r in rows)


def test_send_after_close_does_not_spawn(make_cli, argv_log):
    s = LiveSession(make_cli(), system="S", stage=LIVE)
    s.start()
    # The child only logs argv once the interpreter has booted; closing earlier kills it
    # before it writes anything (slow-startup shells), leaving no log to assert on.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and not (argv_log.exists() and p_calls(argv_log)):
        time.sleep(0.05)
    s.close()
    r = s.send("late")
    s.start()
    assert not r.ok and not s.alive and len(p_calls(argv_log)) == 1


def test_dead_process_fails_fast(set_mode, make_cli):
    import time
    set_mode("die_after:1")
    s = LiveSession(make_cli(), system="S", stage=StageCfg("haiku", "low", 20))
    s.start()
    try:
        assert s.send("a").ok
        time.sleep(0.5)  # let the reader queue the EOF sentinel
        t0 = time.monotonic()
        r = s.send("b")
        assert not r.ok and time.monotonic() - t0 < 5
    finally:
        s.close()


def test_timeout_kills_and_reports(set_mode, make_cli):
    set_mode("sleep:5")
    s = LiveSession(make_cli(), system="S", stage=StageCfg("haiku", "low", 0.5))
    s.start()
    r = s.send("a")
    assert not r.ok and r.error_kind == "timeout" and not s.alive


@pytest.mark.live
def test_real_session_latency(tmp_path):
    s = LiveSession(ClaudeCli(["claude"], UsageLog(tmp_path / "u.jsonl")),
                    system="Reply tersely.", stage=StageCfg("haiku", "low", 60))
    s.start()
    walls = []
    try:
        for i in range(3):
            r = s.send(f"Reply with exactly: OK{i}")
            assert r.ok, r.error_text
            walls.append(r.usage.wall_ms)
    finally:
        s.close()
    print("live wall_ms per turn:", walls)
    assert all(w < 3000 for w in walls), walls
