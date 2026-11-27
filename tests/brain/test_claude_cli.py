import sys
from pathlib import Path

import pytest

from oncall_copilot.brain.claude_cli import ClaudeCli, classify_error
from oncall_copilot.brain.usage import UsageLog
from oncall_copilot.config import StageCfg

from .conftest import last_call, read_jsonl

LIVE = StageCfg("haiku", "low", 30)


def test_child_env_drops_api_keys(monkeypatch, make_cli):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "y")
    env = make_cli().child_env()
    assert "ANTHROPIC_API_KEY" not in env and "ANTHROPIC_AUTH_TOKEN" not in env


def test_isolation_flags_present_and_no_bare(argv_log, make_cli):
    make_cli().one_shot("hi", system="S", stage=LIVE, purpose="ping")
    argv = last_call(argv_log)["argv"]
    for flag in ["--tools", "--strict-mcp-config", "--setting-sources", "--disable-slash-commands",
                 "--no-session-persistence", "--system-prompt-file", "--effort"]:
        assert flag in argv
    assert "--bare" not in argv
    assert argv[argv.index("--model") + 1] == "haiku"
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert argv[argv.index("--mcp-config") + 1] == '{"mcpServers":{}}'


def test_effort_omitted_when_none(make_cli):
    args = make_cli().base_args("haiku", None, Path("s.md"))
    assert "--effort" not in args


def test_runs_in_neutral_cwd(argv_log, make_cli):
    make_cli().one_shot("hi", system="S", stage=LIVE, purpose="t")
    cwd = Path(last_call(argv_log)["cwd"]).resolve()
    assert cwd != Path.cwd().resolve() and Path.cwd().resolve() not in cwd.parents


def test_echo_roundtrip_unicode(make_cli):
    text = "Zoë paid €40 — “urgent”"
    r = make_cli().one_shot(text, system="S", stage=LIVE, purpose="t")
    assert r.ok and r.text == text
    assert r.usage.input_tokens == 11 and r.usage.output_tokens == 7
    assert r.usage.thinking_tokens == 4 and r.usage.cache_read == 5 and r.usage.cache_creation == 3


def test_multiline_roundtrip_no_crlf(make_cli):
    r = make_cli().one_shot("line1\nline2", system="S", stage=LIVE, purpose="t")
    assert r.ok and r.text == "line1\nline2"


def test_system_file_has_no_crlf():
    f = ClaudeCli.write_system_file("a\nb\n")
    try:
        assert Path(f).read_bytes() == b"a\nb\n"
    finally:
        Path(f).unlink()


def test_json_payload_mode(set_mode, make_cli):
    set_mode('json:{"say":"hi"}')
    assert make_cli().one_shot("x", system="S", stage=LIVE, purpose="t").text == '{"say":"hi"}'


def test_limit_error_classified(set_mode, make_cli):
    set_mode("limit")
    r = make_cli().one_shot("x", system="S", stage=LIVE, purpose="t", retries=0)
    assert not r.ok and r.error_kind == "limit" and r.text is None


def test_auth_error_classified_and_not_retried(set_mode, make_cli, usage_path):
    set_mode("auth")
    r = make_cli().one_shot("x", system="S", stage=LIVE, purpose="t", retries=2)
    assert r.error_kind == "auth" and len(read_jsonl(usage_path)) == 1


def test_timeout_kills_and_retries_once(set_mode, make_cli, usage_path):
    set_mode("sleep:5")
    r = make_cli().one_shot("x", system="S", stage=StageCfg("haiku", "low", 1), purpose="t", retries=1)
    assert r.error_kind == "timeout"
    rows = [x for x in read_jsonl(usage_path) if x["purpose"] == "t"]
    assert len(rows) == 2 and [x["attempt"] for x in rows] == [1, 2]


def test_garbage_stdout_is_parse_error(set_mode, make_cli):
    set_mode("garbage")
    r = make_cli().one_shot("x", system="S", stage=LIVE, purpose="t", retries=0)
    assert not r.ok and r.error_kind == "parse"


def test_missing_cli_is_reported_not_raised(usage_path):
    r = ClaudeCli(["definitely-not-a-real-binary-xyz"], UsageLog(usage_path)).one_shot(
        "x", system="S", stage=LIVE, purpose="t")
    assert not r.ok and r.error_kind == "other" and "not found" in r.error_text.lower()


def test_version_and_auth_status(make_cli, monkeypatch):
    cli = make_cli()
    assert cli.version() == "2.1.295 (Claude Code)"
    assert cli.auth_status()["authMethod"] == "claude.ai"
    monkeypatch.setenv("FAKE_CLAUDE_AUTH", "logged_out")
    assert cli.auth_status()["loggedIn"] is False


def test_version_none_when_missing(usage_path):
    cli = ClaudeCli(["definitely-not-a-real-binary-xyz"], UsageLog(usage_path))
    assert cli.version() is None and cli.auth_status() is None


@pytest.mark.parametrize("text,kind", [
    ("Claude usage limit reached", "limit"), ("You hit the 5-hour limit", "limit"),
    ("Not logged in · Please run /login", "auth"), ("HTTP 401", "auth"),
    ("getaddrinfo ENOTFOUND api", "network"), ("boom", "other"),
])
def test_classify_error(text, kind):
    assert classify_error(text) == kind


@pytest.mark.live
def test_real_cli_ping(tmp_path):
    r = ClaudeCli(["claude"], UsageLog(tmp_path / "u.jsonl")).one_shot(
        "Reply with exactly: OK", system="Reply tersely.",
        stage=StageCfg("haiku", "low", 60), purpose="ping")
    assert r.ok and "OK" in r.text


def _npm_shim_on_path(tmp_path, monkeypatch):
    """A `claude.cmd` like the npm package installs; running it would create `ran.txt`."""
    d = tmp_path / "npm"
    d.mkdir()
    marker = tmp_path / "ran.txt"
    (d / "claude.cmd").write_text(f'@echo off\r\necho ran> "{marker}"\r\n', encoding="utf-8")
    monkeypatch.setenv("PATH", str(d))
    monkeypatch.setenv("PATHEXT", ".COM;.EXE;.BAT;.CMD")
    return marker


def test_npm_shim_detected_and_never_run(tmp_path, monkeypatch, usage_path):
    marker = _npm_shim_on_path(tmp_path, monkeypatch)
    cli = ClaudeCli(["claude"], UsageLog(usage_path))
    assert cli.is_npm_shim()
    r = cli.one_shot("x", system="S", stage=LIVE, purpose="t")
    assert not r.ok and r.error_text.startswith("Claude CLI found as an npm shim")
    assert cli.version() is None and cli.auth_status() is None
    assert not marker.exists()  # never routed through cmd.exe


def test_command_uses_resolved_executable(monkeypatch, usage_path):
    exe = Path(sys.executable)
    monkeypatch.setenv("PATH", str(exe.parent))
    cli = ClaudeCli([exe.stem, "-I"], UsageLog(usage_path))
    cmd = cli.base_args("haiku", None, Path("s.md"))
    assert Path(cmd[0]).resolve() == exe.resolve() and cmd[1] == "-I"
    assert not cli.is_npm_shim()
