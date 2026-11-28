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
from tests.fakes.audio import EnergyDetector, write_wav
from tests.fakes.fake_speech import ScriptedEngine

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
        self.env.send_gate.wait(5)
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
        self.send_gate = threading.Event()
        self.send_gate.set()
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


def make_app(tmp_path, env, health=GREEN, client_text="The checkout page keeps failing since morning",
             auto=False):
    s = load_settings(ROOT)
    s.gates.auto_answer = auto
    s.paths.data_dir = tmp_path / "data"
    s.timers.offline_recheck_s = 0.2
    client = write_wav(tmp_path / "c.wav", [(1.0, 0.3), (3.0, 0.0)])
    eng = write_wav(tmp_path / "e.wav", [(4.0, 0.0)])
    engine = ScriptedEngine({0.3: client_text} if client_text else {})
    return App(
        s, store=CallStore(s.paths.data_dir), cli=env.cli, root=ROOT,
        sources_factory=lambda _s: [WavFileSource(client, "client"), WavFileSource(eng, "engineer")],
        engine_factory=lambda _s: engine, detector_factory=EnergyDetector,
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


def ask(app, env):
    """Press Answer once the first line is in and the pre-warm turn is done."""
    assert wait_for(lambda: app.model.transcript_len() >= 1 and app._guide is not None
                    and env.sent and not app._guide.busy)
    app.answer_now()


def test_guidance_reaches_panel_and_deep_fills_drawer(tmp_path):
    env = Env()
    app = make_app(tmp_path, env)
    start(app)
    ask(app, env)
    assert wait_for(lambda: app.model.to_view()["say"])
    v = app.model.to_view()
    assert v["say"] == "Could you share the exact error text?"
    assert v["drawer"]["alt"] == ["Which version?"]
    app.think_deeper()  # the engineer asks; it lands in the drawer and the case state
    assert wait_for(lambda: app.model.to_view()["drawer"]["troubleshooting"]["likely"] == "Stale cache")
    assert app._cs.state.hypotheses[0]["text"] == "Stale cache"
    app.end_call()


def test_red_health_is_transcript_only_no_live_session(tmp_path):
    env = Env()
    app = make_app(tmp_path, env, health=HealthStatus(Level.RED, "Claude CLI not found", "Install"))
    start(app)
    app.wait_until_done(15)
    assert env.sessions == [] and app.model.to_view()["say"] == ""
    assert [t["speaker"] for t in app.model.to_view()["transcript"]] == ["client"]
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
    ask(app, env)
    assert wait_for(lambda: app.model.to_view()["say"])
    app.think_deeper()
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
    ask(app, env)
    assert wait_for(lambda: app.model.to_view()["drawer"]["alt"])
    app.mark_asked("Which version?")
    assert app.model.to_view()["drawer"]["alt"] == []
    assert "Which version?" in app._cs.state.asked
    app.end_call()


def test_answer_now_and_think_deeper_without_call_are_noops(tmp_path):
    app = make_app(tmp_path, Env())
    app.answer_now()
    app.think_deeper()
    app.mark_asked("x")


def test_hotkey_registration_failure_is_survivable():
    def boom(*a, **k):
        raise RuntimeError("no hook permission")

    assert register_hotkey(lambda: None, add_hotkey=boom) is False
    seen = []
    assert register_hotkey(lambda: None, add_hotkey=lambda keys, cb: seen.append(keys)) is True
    assert seen == ["ctrl+shift+space"]
    # the settings value is what gets bound
    assert register_hotkey(lambda: None, "ctrl+alt+h",
                           add_hotkey=lambda keys, cb: seen.append(keys)) is True
    assert seen[-1] == "ctrl+alt+h"


def test_main_binds_hotkey_from_settings(monkeypatch, tmp_path):
    import oncall_copilot.__main__ as entry
    import oncall_copilot.app as app_mod
    import oncall_copilot.ui.bridge as bridge_mod

    bound = []
    monkeypatch.setattr(app_mod, "register_hotkey", lambda cb, keys: bound.append(keys))

    class NoWindow:
        def __init__(self, *a, **k):
            pass

        def run(self, **k):
            pass

    monkeypatch.setattr(bridge_mod, "Bridge", NoWindow)
    monkeypatch.setattr(entry.os, "chdir", lambda _p: None)
    s = load_settings(ROOT)
    s.gates.auto_answer = True
    s.ui.hotkey = "ctrl+alt+h"
    s.paths.data_dir = tmp_path
    monkeypatch.setattr(entry, "load_settings", lambda _r: s)
    monkeypatch.setattr(entry, "_setup_logging", lambda _d: None)
    entry.cmd_run(ROOT)
    assert bound == ["ctrl+alt+h"]


def test_settings_gate_values_reach_live_gate(tmp_path):
    env = Env()
    app = make_app(tmp_path, env)
    app.settings.gates.min_words = 2
    app.settings.gates.backchannels = ["roger that"]
    start(app)
    assert wait_for(lambda: app._guide is not None)
    gate = app._guide._gate
    assert gate._min_words == 2 and gate._phrases == ("roger that",)
    app.end_call()


def test_state_mutations_serialized_under_app_lock(tmp_path):
    from oncall_copilot.brain.live import LiveGuide
    from oncall_copilot.brain.gates import TurnGate
    from oncall_copilot.brain.schemas import DeepReply, Hypothesis

    class NoKb:
        def search(self, q, k=3):
            return []

    env = Env()
    app = make_app(tmp_path, env)
    app.startup().join(5)
    app.start_call("")
    cs = app._cs
    guide = LiveGuide(env.factory, TurnGate(), NoKb(), cs.state, app.settings,
                      lambda u: None, lambda s: None, lambda: None, lambda r: None,
                      state_lock=app._state_lock)
    n = 300

    def live():
        for i in range(n):
            reply = json.loads(REPLY)
            reply["facts"] = [f"live fact {i}"]
            reply["alt"] = [f"Question {i}?"]
            guide._handle_reply(json.dumps(reply))

    def deep():
        for i in range(n):
            app._on_deep_done(app._call_gen, DeepReply(hypotheses=[Hypothesis(text="h")],
                                                       ruled_out=[f"thing {i}"]))

    def asked():
        for i in range(n):
            app.mark_asked(f"Question {i}?")

    ts = [threading.Thread(target=f) for f in (live, deep, asked)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    facts = cs.state.facts
    assert len(facts) == len(set(f.lower() for f in facts))
    assert {f"live fact {i}" for i in range(n)} <= set(facts)
    assert not any(f.startswith("ruled out:") for f in facts)  # kept in their own capped list
    assert cs.state.ruled_out == [f"thing {i}" for i in range(n - 8, n)]
    assert len(cs.state.asked) == len({a.lower() for a in cs.state.asked})
    app.end_call()


def test_opening_segments_reach_guide_even_before_capture_starts(tmp_path):
    env = Env()
    app = make_app(tmp_path, env)
    order = []
    import oncall_copilot.app as appmod
    real = appmod.LivePipeline

    class Spy(real):
        def start(self):
            order.append(app._guide is not None)
            super().start()

    orig = appmod.LivePipeline
    appmod.LivePipeline = Spy
    try:
        start(app)
        assert order == [True]  # guide exists before the first frame can arrive
    finally:
        appmod.LivePipeline = orig
    app.end_call()


def test_stale_deep_reply_never_reaches_next_call(tmp_path):
    from oncall_copilot.brain.schemas import DeepReply, Hypothesis
    env = Env()
    app = make_app(tmp_path, env)
    start(app)
    old_gen = app._call_gen
    app.end_call()
    app.start_call("second")
    app._on_deep_done(old_gen, DeepReply(hypotheses=[Hypothesis(text="stale")]))
    assert app.model.to_view()["drawer"]["troubleshooting"]["likely"] != "stale"
    assert all(h["text"] != "stale" for h in app._cs.state.hypotheses)
    app.end_call()


def test_red_auth_at_start_updates_status_dot_and_fix(tmp_path):
    env = Env()
    app = make_app(tmp_path, env)
    app._auth_check = lambda: HealthStatus(Level.RED, "Not signed in to Claude", "Run `claude auth login`")
    start(app)
    assert wait_for(lambda: app.model.to_view()["status"]["level"] == "red")
    v = app.model.to_view()
    assert v["status"]["text"] == "Not signed in to Claude" and v["transcript_only"] is True
    assert env.sessions == []
    app.end_call()


def test_deep_result_reaches_the_next_haiku_turn(tmp_path):
    env = Env()
    app = make_app(tmp_path, env)
    start(app)
    ask(app, env)
    assert wait_for(lambda: app.model.to_view()["say"])
    app.think_deeper()
    assert wait_for(lambda: app.model.to_view()["drawer"]["troubleshooting"]["likely"] == "Stale cache")
    assert not any("[DEEP]" in m for m in env.sent)
    assert wait_for(lambda: not app._guide.busy)
    app.answer_now()  # next turn carries the compact deep line
    assert wait_for(lambda: any("[DEEP] likely: Stale cache; next: Clear it" in m for m in env.sent))
    app.end_call()


def test_kb_index_built_once_at_startup_off_the_call_path(tmp_path, monkeypatch):
    import oncall_copilot.app as appmod
    release, built = threading.Event(), []

    class SlowKb:
        def __init__(self, folder):
            built.append(folder)
            release.wait(10)  # indexing a big knowledge folder

        def search(self, q, k=3):
            return ["hit"]

    monkeypatch.setattr(appmod, "LocalBM25Source", SlowKb)
    env = Env()
    app = make_app(tmp_path, env)
    app.startup().join(5)
    assert wait_for(lambda: built)  # indexing started at startup
    t0 = time.monotonic()
    app.start_call("t")
    assert time.monotonic() - t0 < 2  # Start call never waits on the index
    assert app._get_kb().search("anything") == []  # not ready yet: no snippets, no blocking
    release.set()
    assert wait_for(lambda: app._get_kb().search("anything") == ["hit"])
    app.end_call()
    app.start_call("again")
    app.end_call()
    assert len(built) == 1  # built once, reused by every call


# ---- Task 7: streaming pipeline, manual Answer, activity and the deeper hint ----------------
from oncall_copilot.brain.activity import ClaudeActivity  # noqa: E402
from oncall_copilot.brain.claude_cli import Usage  # noqa: E402


def test_answer_marks_lines_sent_and_queues_turn(tmp_path):
    env = Env()
    app = make_app(tmp_path, env, client_text="our sync stopped this morning")
    start(app)
    ask(app, env)
    assert wait_for(lambda: app.model.to_view()["say"])
    v = app.model.to_view()
    assert v["transcript"] and all(line["sent"] for line in v["transcript"])
    assert "C: our sync stopped this morning" in env.sent[-1]
    app.end_call()


def test_partial_reaches_view_and_answer_snapshot(tmp_path):
    env = Env()
    app = make_app(tmp_path, env)
    start(app)
    assert wait_for(lambda: app._guide is not None and env.sent and not app._guide.busy)
    app._on_partial(app._cs, "client", "the sync is still")
    assert app.model.to_view()["partials"]["client"] == "the sync is still"
    app.answer_now()
    assert wait_for(lambda: any("the sync is still" in m for m in env.sent[1:]))
    app.end_call()


def test_needs_deeper_sets_hint_without_sonnet_call(tmp_path):
    env = Env()  # REPLY carries needs_deeper: true
    app = make_app(tmp_path, env)
    start(app)
    ask(app, env)
    assert wait_for(lambda: app.model.to_view()["deeper_hint"])
    assert env.deep_calls == 0
    app.end_call()


def test_auto_answer_still_fires_turns_when_enabled(tmp_path):
    env = Env()
    app = make_app(tmp_path, env, auto=True)
    start(app)
    assert wait_for(lambda: app.model.to_view()["say"])
    assert env.deep_calls == 0
    app.end_call()


def test_activity_reaches_panel_and_previous_call_is_ignored(tmp_path):
    env = Env()
    app = make_app(tmp_path, env)
    start(app)
    old_gen = app._call_gen
    app._on_activity(old_gen, ClaudeActivity("answer", "start", "haiku", sent="old question"))
    assert [b["kind"] for b in app.model.to_view()["claude"]["busy"]] == ["answer"]
    app.end_call()
    app.start_call("second")
    new_gen = app._call_gen
    assert new_gen != old_gen
    app._on_activity(new_gen, ClaudeActivity("answer", "start", "haiku", sent="new question"))
    before = app.model.to_view()
    assert [b["kind"] for b in before["claude"]["busy"]] == ["answer"]
    assert before["saw"]["text"] == "new question"
    # call 1's late answer END arrives while call 2's answer is in flight
    app._on_activity(old_gen, ClaudeActivity("answer", "end", "haiku", ok=True,
                                             usage=Usage(input_tokens=10, output_tokens=5, wall_ms=1234)))
    after = app.model.to_view()
    assert after["claude"]["busy"] == before["claude"]["busy"]
    assert after["claude"]["last"] == before["claude"]["last"]
    assert after["saw"] == before["saw"]
    app.end_call()


def test_pipeline_gets_lag_and_detector_wiring(tmp_path, monkeypatch):
    import oncall_copilot.app as appmod
    seen = {}
    real = appmod.LivePipeline

    class Spy(real):
        def __init__(self, sources, engine, **kw):
            seen.update(kw)
            super().__init__(sources, engine, **kw)

    monkeypatch.setattr(appmod, "LivePipeline", Spy)
    app = make_app(tmp_path, Env())
    start(app)
    assert seen["on_lag"] == app.model.set_lag
    assert seen["detector_factory"] is app._detector_factory
    assert isinstance(seen["lag_now"](), float)
    app.end_call()


def test_speaking_flags_reach_model_for_both_sides(tmp_path):
    app = make_app(tmp_path, Env())
    app._on_speaking("client", True)
    app._on_speaking("engineer", True)
    assert app.model.to_view()["speaking"] == {"client": True, "engineer": True}
    assert app._client_speaking is True


def test_partial_for_an_ended_call_is_dropped(tmp_path):
    app = make_app(tmp_path, Env())
    start(app)
    old_cs = app._cs
    app.end_call()
    app.start_call("second")
    stale = "words from the call that ended"
    app._on_partial(old_cs, "engineer", stale)
    assert stale not in app._partials.values()
    assert stale not in app.model.to_view()["partials"].values()
    app._on_partial(app._cs, "engineer", "words from this call")
    assert app._partials["engineer"] == "words from this call"
    app.end_call()


def test_real_answer_and_think_deeper_drive_claude_activity(tmp_path):
    env = Env()
    app = make_app(tmp_path, env)
    start(app)
    assert wait_for(lambda: app.model.transcript_len() >= 1 and app._guide is not None
                    and env.sent and not app._guide.busy)
    env.send_gate.clear()
    app.answer_now()
    assert wait_for(lambda: [b["kind"] for b in app.model.to_view()["claude"]["busy"]] == ["answer"])
    assert app.model.to_view()["saw"]["text"]  # what Claude is being sent
    env.send_gate.set()
    assert wait_for(lambda: app.model.to_view()["claude"]["last"]
                    and app.model.to_view()["claude"]["last"]["kind"] == "answer")
    assert app.model.to_view()["claude"]["busy"] == []
    env.deep_gate.clear()
    app.think_deeper()
    assert wait_for(lambda: [b["kind"] for b in app.model.to_view()["claude"]["busy"]] == ["deep"])
    deep_saw = app.model.to_view()["saw"]["text"]
    env.deep_gate.set()
    assert wait_for(lambda: app.model.to_view()["claude"]["last"]["kind"] == "deep")
    assert app.model.to_view()["claude"]["busy"] == [] and deep_saw
    app.end_call()
