import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from oncall_copilot.app import App, register_hotkey
from oncall_copilot.audio.capture import WavFileSource
from oncall_copilot.brain.claude_cli import CallResult
from oncall_copilot.brain.health import HealthStatus, Level
from oncall_copilot.config import load_settings
from oncall_copilot.session.store import CallStore
from tests.audio.test_pipeline import EnergyDetector, FakeTranscriber, write_wav

ROOT = Path(__file__).resolve().parents[1]
GREEN = HealthStatus(Level.GREEN, "Connected")
REPLY = json.dumps({"chg": 1, "say": "Could you share the exact error text?",
                    "next": {"kind": "ask", "text": "Get the exact error", "src": "general"},
                    "alt": ["Which version?"], "needs_deeper": True})
DEEP = json.dumps({"hypotheses": [{"text": "Stale cache"}], "next_steps": ["Clear it"],
                   "ruled_out": ["Licence"]})


class FakeSession:
    def __init__(self, env):
        self.env, self.turns, self.alive, self.closed = env, 0, True, False

    def start(self):
        pass

    def send(self, text):
        self.turns += 1
        self.env.sent.append(text)
        if self.env.fail:
            return CallResult(False, None, "other", "boom")
        if "Call is starting" in text:
            return CallResult(True, '{"chg":0}', None, None)
        return CallResult(True, REPLY, None, None)

    def close(self):
        self.alive, self.closed = False, True


class Env:
    def __init__(self):
        self.sent, self.fail, self.sessions = [], False, []
        self.deep_gate = threading.Event()
        self.deep_gate.set()
        self.deep_calls = 0
        self.cli = SimpleNamespace(one_shot=self.one_shot)

    def factory(self):
        s = FakeSession(self)
        self.sessions.append(s)
        return s

    def one_shot(self, prompt, **kw):
        self.deep_calls += 1
        self.deep_gate.wait(5)
        return CallResult(True, DEEP, None, None)


def make_app(tmp_path, env, health=GREEN, client_text="The checkout page keeps failing since morning"):
    s = load_settings(ROOT)
    s.paths.data_dir = tmp_path / "data"
    s.timers.offline_recheck_s = 0.2
    client = write_wav(tmp_path / "c.wav", [(1.0, 0.3), (3.0, 0.0)])
    eng = write_wav(tmp_path / "e.wav", [(4.0, 0.0)])
    tr = FakeTranscriber({0.3: client_text, 0.0: ""})
    return App(
        s, store=CallStore(s.paths.data_dir), cli=env.cli, root=ROOT,
        sources_factory=lambda _s: [WavFileSource(client, "client"), WavFileSource(eng, "engineer")],
        transcriber_factory=lambda _s: tr, detector_factory=EnergyDetector,
        health_fn=lambda: health, live_session_factory=env.factory,
        auth_check=lambda: GREEN)


def wait_for(pred, timeout=8.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def start(app, ticket="t"):
    app.startup().join(5)
    app.start_call(ticket)


def test_guidance_reaches_panel_and_deep_fills_drawer(tmp_path):
    env = Env()
    app = make_app(tmp_path, env)
    start(app)
    assert wait_for(lambda: app.model.to_view()["say"])
    v = app.model.to_view()
    assert v["say"] == "Could you share the exact error text?"
    assert v["drawer"]["alt"] == ["Which version?"]
    # needs_deeper triggered a deep analysis that landed in the drawer and the case state
    assert wait_for(lambda: app.model.to_view()["drawer"]["troubleshooting"]["likely"] == "Stale cache")
    assert app._cs.state.hypotheses[0]["text"] == "Stale cache"
    app.end_call()


def test_red_health_is_transcript_only_no_live_session(tmp_path):
    env = Env()
    app = make_app(tmp_path, env, health=HealthStatus(Level.RED, "Claude CLI not found", "Install"))
    start(app)
    app.wait_until_done(15)
    assert env.sessions == [] and app.model.to_view()["say"] == ""
    assert [t["speaker"] for t in app.model.to_view()["drawer"]["transcript"]] == ["client"]
    app.end_call()


def test_failed_begin_pauses_then_recheck_resumes(tmp_path):
    env = Env()
    env.fail = True
    app = make_app(tmp_path, env)
    start(app)
    assert wait_for(lambda: app.model.to_view()["cue"] and "paused" in app.model.to_view()["cue"])
    env.fail = False
    assert wait_for(lambda: app.model.to_view()["cue"] is None)
    app.end_call()


def test_late_deep_result_after_end_call_is_dropped(tmp_path):
    env = Env()
    env.deep_gate.clear()
    app = make_app(tmp_path, env)
    start(app)
    assert wait_for(lambda: env.deep_calls == 1)
    cs = app._cs
    app.end_call()
    env.deep_gate.set()
    time.sleep(0.4)
    assert cs.state.hypotheses == []
    assert app.model.to_view()["drawer"]["troubleshooting"]["likely"] == ""


def test_mark_asked_updates_state_and_panel(tmp_path):
    env = Env()
    app = make_app(tmp_path, env)
    start(app)
    assert wait_for(lambda: app.model.to_view()["drawer"]["alt"])
    app.mark_asked("Which version?")
    assert app.model.to_view()["drawer"]["alt"] == []
    assert "Which version?" in app._cs.state.asked
    app.end_call()


def test_help_now_and_think_deeper_without_call_are_noops(tmp_path):
    app = make_app(tmp_path, Env())
    app.help_now()
    app.think_deeper()
    app.mark_asked("x")


def test_hotkey_registration_failure_is_survivable():
    def boom(*a, **k):
        raise RuntimeError("no hook permission")

    assert register_hotkey(lambda: None, add_hotkey=boom) is False
    seen = []
    assert register_hotkey(lambda: None, add_hotkey=lambda keys, cb: seen.append(keys)) is True
    assert seen == ["ctrl+shift+space"]
