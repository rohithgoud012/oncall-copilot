from pathlib import Path
import time

from oncall_copilot.brain.claude_cli import CallResult, ClaudeCli, Usage
from oncall_copilot.brain.health import (HealthMonitor, Level, check_startup,
                                         status_from_result)
from oncall_copilot.brain.usage import UsageLog
from oncall_copilot.config import load_settings

from .conftest import read_jsonl

ROOT = Path(__file__).resolve().parents[2]


def test_cli_missing(usage_path):
    cli = ClaudeCli(["does-not-exist-xyz"], UsageLog(usage_path))
    st = check_startup(cli, load_settings(ROOT))
    assert st.level is Level.RED
    assert st.message == "Claude CLI not found"
    assert st.fix == "Install Claude Code, then run `claude auth login`"


def test_logged_out(make_cli, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_AUTH", "logged_out")
    st = check_startup(make_cli(), load_settings(ROOT))
    assert (st.level, st.message, st.fix) == (Level.RED, "Not signed in to Claude",
                                              "Run `claude auth login`")


def test_api_key_auth(make_cli, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_AUTH", "api_key")
    st = check_startup(make_cli(), load_settings(ROOT))
    assert (st.level, st.message, st.fix) == (
        Level.RED, "Claude is not using a subscription login",
        "Run `claude auth login` with your Claude account")


def test_limit_on_ping(make_cli, set_mode):
    set_mode("limit")
    st = check_startup(make_cli(), load_settings(ROOT))
    assert (st.level, st.message, st.fix) == (Level.RED, "Subscription limit reached",
                                              "Wait for your limit to reset")


def test_network_error():
    r = CallResult(False, None, "network", "getaddrinfo ENOTFOUND", Usage())
    st = status_from_result(r)
    assert (st.level, st.message, st.fix) == (Level.RED, "No network", "Check your connection")


def test_slow_is_amber(make_cli, set_mode):
    set_mode("sleep:0.3")
    s = load_settings(ROOT)
    r = make_cli().one_shot("hi", system="x", stage=s.claude.stages["ping"], purpose="ping",
                            retries=0)
    st = status_from_result(r, slow_ms=50)
    assert (st.level, st.message, st.fix) == (Level.AMBER, "Claude is slow", None)
    ok = CallResult(True, "OK", None, None, Usage(wall_ms=10))
    assert status_from_result(ok, slow_ms=50).level is Level.GREEN


def test_ok_is_green(make_cli, set_mode):
    set_mode("echo")
    st = check_startup(make_cli(), load_settings(ROOT))
    assert (st.level, st.message, st.fix) == (Level.GREEN, "Connected", None)


def test_idle_check_uses_no_tokens(make_cli, argv_log):
    seen = []
    mon = HealthMonitor(make_cli(), load_settings(ROOT), seen.append, interval_s=0.1)
    mon.start_idle()

    def argvs():
        return [e["argv"] for e in read_jsonl(argv_log)] if argv_log.exists() else []

    # poll instead of a fixed sleep: each check spawns two subprocesses
    deadline = time.monotonic() + 15
    while not (seen and any(a[:2] == ["auth", "status"] for a in argvs())):
        assert time.monotonic() < deadline, "idle check never ran"
        time.sleep(0.05)
    mon.stop()
    assert any(a[:2] == ["auth", "status"] for a in argvs())
    assert not any("-p" in a for a in argvs())
    assert len(seen) == 1  # on_change only fires on change


def test_report_notifies_on_change_only(make_cli):
    seen = []
    mon = HealthMonitor(make_cli(), load_settings(ROOT), seen.append)
    ok = CallResult(True, "x", None, None, Usage(wall_ms=1))
    bad = CallResult(False, None, "limit", "usage limit", Usage())
    mon.report(ok)
    mon.report(ok)
    mon.report(bad)
    assert [x.level for x in seen] == [Level.GREEN, Level.RED]


def test_npm_shim_health_message(tmp_path, monkeypatch, usage_path):
    from .test_claude_cli import _npm_shim_on_path
    _npm_shim_on_path(tmp_path, monkeypatch)
    st = check_startup(ClaudeCli(["claude"], UsageLog(usage_path)), load_settings(ROOT))
    assert (st.level, st.message, st.fix) == (
        Level.RED, "Claude CLI found as an npm shim",
        "Install the native Claude Code build (claude.exe)")


def test_model_not_found_is_not_cli_missing():
    r = CallResult(False, None, "other", "model not found: claude-haiku-9", Usage())
    assert status_from_result(r).message == "Claude is not responding"
    missing = CallResult(False, None, "other", "Claude CLI not found: 'claude'", Usage())
    assert status_from_result(missing).message == "Claude CLI not found"
