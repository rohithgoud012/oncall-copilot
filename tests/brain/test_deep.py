import json
import threading
from pathlib import Path

from oncall_copilot.brain.claude_cli import CallResult
from oncall_copilot.brain.deep import DeepAnalyzer
from oncall_copilot.config import load_settings
from oncall_copilot.session.models import CaseState, Segment

from .conftest import last_call, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = "deep system prompt"
REPLY = {
    "hypotheses": [{"text": "DNS cache stale", "likelihood": "high",
                    "evidence": "resolves old IP", "src": "general"}],
    "next_steps": ["Flush DNS cache"],
    "ruled_out": ["Firewall block"],
}
LAST = [Segment("client", 0.0, 1.0, "The site still shows the old page")]


class GatedCli:
    """Stands in for ClaudeCli: one_shot blocks until released, then returns `text`."""

    def __init__(self, text=json.dumps(REPLY), ok=True):
        self.text, self.ok = text, ok
        self.gate = threading.Event()
        self.prompts: list[str] = []

    def one_shot(self, prompt, *, system, stage, purpose, retries=1):
        self.prompts.append(prompt)
        self.gate.wait(5)
        if not self.ok:
            return CallResult(False, None, "network", "boom")
        return CallResult(True, self.text, None, None)


def _analyzer(cli, done):
    return DeepAnalyzer(cli, load_settings(ROOT), SYSTEM, on_done=done.append)


def test_runs_sonnet_low_in_background(set_mode, make_cli, argv_log, usage_path):
    set_mode("json:" + json.dumps(REPLY))
    got = []
    a = _analyzer(make_cli(), got)
    assert a.request(CaseState(), LAST, [], now=0.0) is True
    assert a.wait(5)
    argv = last_call(argv_log)["argv"]
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--effort") + 1] == "low"
    assert len(got) == 1
    assert got[0].next_steps == ["Flush DNS cache"]
    assert got[0].hypotheses[0].text == "DNS cache stale"
    assert [r["purpose"] for r in read_jsonl(usage_path)] == ["deep"]


def test_cooldown_60s(set_mode, make_cli):
    set_mode("json:" + json.dumps(REPLY))
    got = []
    a = _analyzer(make_cli(), got)
    assert a.request(CaseState(), LAST, [], now=0.0)
    assert a.wait(5)
    assert a.request(CaseState(), LAST, [], now=30.0) is False
    assert a.request(CaseState(), LAST, [], now=61.0) is True
    assert a.wait(5)
    assert len(got) == 2


def test_request_while_running_is_refused():
    cli = GatedCli()
    got = []
    a = _analyzer(cli, got)
    assert a.request(CaseState(), LAST, [], now=0.0)
    assert a.request(CaseState(), LAST, [], now=500.0) is False
    cli.gate.set()
    assert a.wait(5)
    assert len(got) == 1


def test_cancel_drops_result_and_allows_new_request():
    cli = GatedCli()
    got = []
    a = _analyzer(cli, got)
    assert a.request(CaseState(), LAST, [], now=0.0)
    a.cancel()
    cli.gate.set()
    assert a.wait(5)
    assert got == []
    # cooldown still applies after a cancel, but a later request is allowed again
    assert a.request(CaseState(), LAST, [], now=10.0) is False
    assert a.request(CaseState(), LAST, [], now=61.0) is True
    assert a.wait(5)
    assert len(got) == 1


def test_parse_failure_no_callback():
    cli = GatedCli(text="Sure! Here is my analysis: not json")
    got = []
    a = _analyzer(cli, got)
    assert a.request(CaseState(), LAST, [], now=0.0)
    cli.gate.set()
    assert a.wait(5)
    assert got == []


def test_snapshot_taken_at_request_and_state_not_mutated():
    cli = GatedCli()
    got = []
    a = _analyzer(cli, got)
    state = CaseState(facts=["client on VPN"])
    assert a.request(state, LAST, [], now=0.0)
    state.facts.append("LATE FACT")  # mutated while the call is in flight
    cli.gate.set()
    assert a.wait(5)
    assert "LATE FACT" not in cli.prompts[0]
    assert "client on VPN" in cli.prompts[0]
    assert state.hypotheses == []  # analyzer never merges; the app does
    assert len(got) == 1


def test_deep_emits_start_and_end_even_on_failure():
    for ok in (True, False):
        cli = GatedCli(ok=ok)
        acts, got = [], []
        a = DeepAnalyzer(cli, load_settings(ROOT), SYSTEM, on_done=got.append, on_activity=acts.append)
        assert a.request(CaseState(), LAST, [], now=0.0)
        cli.gate.set()
        assert a.wait(5)
        assert [(x.kind, x.phase) for x in acts] == [("deep", "start"), ("deep", "end")]
        assert acts[0].model == "sonnet" and acts[0].sent == cli.prompts[0]
        assert acts[1].ok is ok and acts[1].usage is not None
