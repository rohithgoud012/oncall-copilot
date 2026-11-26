import json
import sys
from pathlib import Path

import pytest

from oncall_copilot.brain.claude_cli import ClaudeCli
from oncall_copilot.brain.usage import UsageLog

FAKE = Path(__file__).resolve().parents[1] / "fakes" / "fake_claude.py"


@pytest.fixture
def argv_log(tmp_path, monkeypatch):
    p = tmp_path / "argv.jsonl"
    monkeypatch.setenv("FAKE_CLAUDE_ARGV_LOG", str(p))
    return p


@pytest.fixture
def usage_path(tmp_path):
    return tmp_path / "usage.jsonl"


@pytest.fixture
def make_cli(usage_path, argv_log):
    def make():
        return ClaudeCli([sys.executable, str(FAKE)], UsageLog(usage_path))
    return make


@pytest.fixture
def set_mode(monkeypatch):
    return lambda m: monkeypatch.setenv("FAKE_CLAUDE_MODE", m)


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def last_call(argv_log):
    """Last argv-log entry that was a -p call."""
    return [e for e in read_jsonl(argv_log) if "-p" in e["argv"]][-1]
