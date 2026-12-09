import wave

import numpy as np

from oncall_copilot.app import App
from oncall_copilot.audio.capture import WavFileSource
from oncall_copilot.brain.health import HealthStatus, Level
from oncall_copilot.config import load_settings
from oncall_copilot.session.store import CallStore
from tests.fakes.audio import EnergyDetector, write_wav
from tests.fakes.fake_speech import ScriptedEngine

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def make_app(tmp_path, keep_audio, engine_factory=None, health=None):
    s = load_settings(ROOT)
    s.gates.auto_answer = False
    s.paths.data_dir = tmp_path / "data"
    s.audio.keep_audio = keep_audio
    client = write_wav(tmp_path / "c.wav", [(1.0, 0.3), (1.5, 0.0)])
    eng = write_wav(tmp_path / "e.wav", [(1.8, 0.0), (1.0, 0.6), (0.7, 0.0)])
    engine = ScriptedEngine({0.3: "sync is failing", 0.6: "checking now"})
    return App(
        s,
        store=CallStore(s.paths.data_dir),
        sources_factory=lambda _s: [WavFileSource(client, "client"),
                                    WavFileSource(eng, "engineer")],
        engine_factory=engine_factory or (lambda _s: engine),
        detector_factory=EnergyDetector,
        health_fn=health or (lambda: HealthStatus(Level.GREEN, "Connected")),
    )


def run_call(app):
    app.startup().join(5)
    app.start_call("ticket 42")
    app.wait_until_done(20)
    app.end_call()


def call_dir(app):
    return next((app.settings.paths.data_dir / "calls").iterdir())


def test_keep_audio_writes_wavs(tmp_path):
    app = make_app(tmp_path, True)
    run_call(app)
    d = call_dir(app)
    for name in ("client.wav", "engineer.wav"):
        with wave.open(str(d / name), "rb") as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        assert np.abs(pcm).max() > 1000
    assert len((d / "transcript.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_no_wavs_by_default(tmp_path):
    app = make_app(tmp_path, False)
    run_call(app)
    d = call_dir(app)
    assert list(d.glob("*.wav")) == []
    view = app.model.to_view()
    assert view["mode"] == "post_call"


def test_live_transcript_reaches_drawer(tmp_path):
    app = make_app(tmp_path, False)
    app.startup().join(5)
    app.start_call("")
    app.wait_until_done(20)
    v = app.model.to_view()
    assert v["mode"] == "live"
    assert sorted(t["speaker"] for t in v["transcript"]) == ["client", "engineer"]
    app.end_call()


def test_engine_load_failure_shows_speech_unavailable(tmp_path):
    def boom(_s):
        raise RuntimeError("no backend")

    app = make_app(tmp_path, False, engine_factory=boom)
    app.startup().join(5)
    app.start_call("")
    v = app.model.to_view()
    assert v["mode"] == "live"
    assert v["cue"] == "Speech model unavailable — Check the internet connection and restart"
    app.end_call()
    assert app.model.to_view()["mode"] == "post_call"


def test_start_disabled_until_health_returns_and_red_is_transcript_only(tmp_path):
    app = make_app(tmp_path, False,
                   health=lambda: HealthStatus(Level.RED, "Claude CLI not found", "Install it"))
    assert app.model.to_view()["status"]["level"] == "checking"
    app.startup().join(5)
    assert app.model.to_view()["status"]["text"] == "Claude CLI not found"
    app.start_call("")
    assert app.model.to_view()["transcript_only"] is True
    app.end_call()


def test_sources_factory_failure_leaves_endable_call(tmp_path):
    app = make_app(tmp_path, True)

    def boom(_s):
        raise OSError("no device")

    app._sources_factory = boom
    app.startup().join(5)
    app.start_call("")
    v = app.model.to_view()
    assert v["mode"] == "live" and v["cue"] == "Audio unavailable"
    app.end_call()
    assert app.model.to_view()["mode"] == "post_call"


def test_second_wav_failure_closes_first_source(tmp_path, monkeypatch):
    app = make_app(tmp_path, True)
    closed = []
    real_factory = app._sources_factory

    def factory(s):
        srcs = real_factory(s)
        for src in srcs:
            orig = src.close
            src.close = lambda orig=orig: (closed.append(1), orig())
        return srcs

    app._sources_factory = factory
    import oncall_copilot.app as appmod
    real = appmod._WavTee
    n = []

    def flaky(src, path):
        n.append(1)
        if len(n) == 2:
            raise OSError("disk")
        return real(src, path)

    monkeypatch.setattr(appmod, "_WavTee", flaky)
    app.startup().join(5)
    app.start_call("")
    assert app.model.to_view()["cue"] == "Audio unavailable"
    assert len(closed) >= 2
    app.end_call()


def test_end_call_during_model_load_does_not_hang(tmp_path):
    import threading
    gate = threading.Event()
    engine = ScriptedEngine({0.3: "a", 0.6: "b"})

    def slow(_s):
        gate.wait(10)
        return engine

    app = make_app(tmp_path, False, engine_factory=slow)
    t = threading.Thread(target=app.start_call, args=("",))
    t.start()
    for _ in range(100):
        if app.model.to_view()["cue"] == "Loading speech model...":
            break
        threading.Event().wait(0.05)
    assert app.model.to_view()["cue"] == "Loading speech model..."
    app.end_call()  # must not block on the load
    assert app.model.to_view()["mode"] == "post_call"
    gate.set()
    t.join(5)
    assert app.model.to_view()["mode"] == "post_call"


def test_fix_cue_cleared_when_health_turns_green(tmp_path):
    app = make_app(tmp_path, False,
                   health=lambda: HealthStatus(Level.RED, "Not signed in", "Run login"))
    app.startup().join(5)
    assert app.model.to_view()["cue"] == "Run login"
    app._on_health_change(HealthStatus(Level.GREEN, "Connected"))
    assert app.model.to_view()["cue"] is None


# ---- Task 17: post-call view and call lifecycle ------------------------------------------
import json  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

from oncall_copilot.brain.claude_cli import CallResult  # noqa: E402
from tests.brain.test_report import REPORT  # noqa: E402
from tests.test_app_guidance import (GREEN, REPLY as REPLY_JSON, Env, FakeSession, ask,  # noqa: E402
                                     make_app as make_guided, wait_for)

RED = HealthStatus(Level.RED, "Claude CLI not found", "Install")


class ReportEnv(Env):
    """Env whose one_shot serves deep analysis and the end-of-call report separately."""

    def __init__(self):
        super().__init__()
        self.report_ok = True
        self.report_gate = threading.Event()
        self.report_gate.set()
        self.report_prompts = []
        self.live_gate = threading.Event()
        self.live_gate.set()
        self.live_started = threading.Event()

    def one_shot(self, prompt, **kw):
        if kw.get("purpose") != "report":
            return super().one_shot(prompt, **kw)
        self.report_prompts.append(prompt)
        self.report_gate.wait(5)
        if not self.report_ok:
            return CallResult(False, None, "network", "boom")
        return CallResult(True, json.dumps(REPORT), None, None)

    def factory(self):
        env = self

        class Slow(FakeSession):
            def send(self, text):
                if "Call is starting" not in text:
                    env.live_started.set()
                    env.live_gate.wait(5)
                return super().send(text)

        s = Slow(self)
        self.sessions.append(s)
        return s


def started(app):
    app.startup().join(5)
    app.start_call("t")
    app.wait_until_done(10)  # transcript in: an empty call would get the stub report


def post(app):
    return app.model.to_view()["post"]


def test_end_call_flow(tmp_path, monkeypatch):
    env = ReportEnv()
    app = make_guided(tmp_path, env)
    started(app)
    ask(app, env)
    assert wait_for(lambda: app.model.to_view()["say"])
    app.wait_until_done(10)
    guide, deep = app._guide, app._deep
    calls = []
    real_end, real_cancel = guide.end, deep.cancel
    monkeypatch.setattr(guide, "end", lambda: (calls.append("guide.end"), real_end()))
    monkeypatch.setattr(deep, "cancel", lambda: (calls.append("deep.cancel"), real_cancel()))
    pipeline = app._pipeline
    real_stop = pipeline.stop
    monkeypatch.setattr(pipeline, "stop", lambda: (calls.append("pipeline.stop"), real_stop()))
    app.end_call()
    assert calls[:3] == ["guide.end", "deep.cancel", "pipeline.stop"]
    assert app.model.to_view()["mode"] == "post_call"
    assert wait_for(lambda: post(app)["email"])
    p = post(app)
    assert p["summary"] == "Client reports login failures since Monday.\nCache cleared, login works."
    assert p["next_steps"] == [{"text": "Confirm login with two users", "owner": "client"}]
    assert p["email"] == REPORT["client_email"] and p["ticket_note"] == REPORT["ticket_note"]
    assert p["report_pending"] is False
    d = next((app.settings.paths.data_dir / "calls").iterdir())
    assert (d / "report.md").exists() and (d / "report.json").exists()


def test_post_call_shows_placeholder_while_writing(tmp_path):
    env = ReportEnv()
    env.report_gate.clear()
    app = make_guided(tmp_path, env)
    started(app)
    app.end_call()
    p = post(app)
    assert p["summary"] == "Writing report..." and p["report_pending"] is False
    assert p["email"] == "" and p["next_steps"] == []
    env.report_gate.set()
    assert wait_for(lambda: post(app)["email"])


def hold_report(app, env):
    """Park the report worker before it builds its prompt, until env.report_gate is set."""
    env.report_gate.clear()
    orig = app._get_report_gen
    app._get_report_gen = lambda: (env.report_gate.wait(5), orig())[1]


def test_late_live_result_after_end_dropped(tmp_path):
    env = ReportEnv()
    env.live_gate.clear()
    app = make_guided(tmp_path, env)
    hold_report(app, env)
    started(app)
    ask(app, env)
    assert env.live_started.wait(8)  # a live turn is in flight
    cs = app._cs
    app.end_call()
    before = app.model.to_view()
    env.live_gate.set()
    time.sleep(0.5)  # the slow turn returns and must be discarded
    assert app.model.to_view() == before
    assert "Which version?" not in cs.state.open_questions
    env.report_gate.set()
    assert wait_for(lambda: post(app)["email"])
    after = app.model.to_view()
    assert after["say"] == "" and after["drawer"]["alt"] == [] and after["mode"] == "post_call"
    assert env.report_prompts and all("Which version?" not in p for p in env.report_prompts)


def test_report_uses_state_snapshot_from_end_call(tmp_path):
    """Defence in depth: even if a late reply still merges into the live state, the report ignores it."""
    env = ReportEnv()
    app = make_guided(tmp_path, env)
    hold_report(app, env)
    started(app)
    app.wait_until_done(10)
    cs, guide = app._cs, app._guide
    app.end_call()
    late = dict(json.loads(REPLY_JSON), alt=["Late question?"], facts=["late fact"])
    guide._handle_reply(json.dumps(late))  # a racing worker merges after End call
    assert "Late question?" in cs.state.open_questions and "late fact" in cs.state.facts
    env.report_gate.set()
    assert wait_for(lambda: post(app)["email"])
    assert env.report_prompts
    assert all("Late question?" not in p and "late fact" not in p for p in env.report_prompts)


def test_late_deep_result_after_end_dropped(tmp_path):
    env = ReportEnv()
    env.deep_gate.clear()
    app = make_guided(tmp_path, env)
    hold_report(app, env)
    started(app)
    ask(app, env)
    assert wait_for(lambda: app.model.to_view()["say"])
    app.think_deeper()
    assert wait_for(lambda: env.deep_calls == 1)
    cs = app._cs
    app.end_call()
    before = app.model.to_view()
    env.deep_gate.set()
    time.sleep(0.5)  # the deep call returns and its result must be discarded
    assert cs.state.hypotheses == []
    assert app.model.to_view() == before
    env.report_gate.set()
    assert wait_for(lambda: post(app)["email"])
    assert cs.state.hypotheses == []
    assert env.report_prompts and all("Stale cache" not in p for p in env.report_prompts)


def test_report_failure_shows_generate_button_and_retry(tmp_path):
    env = ReportEnv()
    env.report_ok = False
    app = make_guided(tmp_path, env)
    started(app)
    app.end_call()
    assert wait_for(lambda: post(app)["report_pending"])
    assert app.store.pending_reports() != []
    env.report_ok = True
    app.generate_report()
    assert wait_for(lambda: post(app)["email"])
    assert post(app)["report_pending"] is False
    assert app.store.pending_reports() == []


def test_late_report_never_reaches_a_newer_call(tmp_path):
    env = ReportEnv()
    env.report_gate.clear()
    app = make_guided(tmp_path, env)
    started(app)
    app.end_call()
    app.start_call("second")  # start from post_call must work
    assert app.model.to_view()["mode"] == "live"
    env.report_gate.set()
    time.sleep(0.5)
    v = app.model.to_view()
    assert v["mode"] == "live" and v["post"]["email"] == ""
    app.end_call()


def test_done_returns_to_idle_and_drops_late_report(tmp_path):
    env = ReportEnv()
    env.report_gate.clear()
    app = make_guided(tmp_path, env)
    started(app)
    app.end_call()
    app.dismiss_post_call()
    assert app.model.to_view()["mode"] == "idle"
    env.report_gate.set()
    time.sleep(0.5)
    v = app.model.to_view()
    assert v["mode"] == "idle" and v["post"]["email"] == ""


def test_copy_and_open_folder(tmp_path):
    env = ReportEnv()
    app = make_guided(tmp_path, env)
    copied, opened = [], []
    app._clipboard = lambda text: copied.append(text)
    app._opener = lambda path: opened.append(path)
    started(app)
    app.end_call()
    assert wait_for(lambda: post(app)["email"])
    assert app.copy("email") is True
    assert app.copy("ticket_note") is True
    assert copied == [REPORT["client_email"], REPORT["ticket_note"]]
    app.open_call_folder()
    assert opened == [app.store.call_dir(app._post_cs.call_id)]


def test_clipboard_failure_does_not_crash(tmp_path):
    env = ReportEnv()
    app = make_guided(tmp_path, env)

    def boom(_t):
        raise OSError("clipboard busy")

    app._clipboard = boom
    started(app)
    app.end_call()
    assert wait_for(lambda: post(app)["email"])
    assert app.copy("email") is False


def test_silence_suggests_end_without_ending(tmp_path):
    env = ReportEnv()
    app = make_guided(tmp_path, env, health=RED)
    app.settings.timers.end_call_suggest_s = 0.6
    started(app)
    app.wait_until_done(10)
    assert wait_for(lambda: app.model.to_view()["cue"] == "Call quiet — end it?")
    assert app.model.to_view()["mode"] == "live" and app._cs is not None  # never auto-ends
    app._on_speaking("client", True)  # speech resumes
    assert wait_for(lambda: app.model.to_view()["cue"] is None)
    app.end_call()


def test_start_blocked_until_startup_health_done(tmp_path):
    gate = threading.Event()
    app = make_app(tmp_path, False,
                   health=lambda: (gate.wait(5), HealthStatus(Level.GREEN, "ok"))[1])
    t = app.startup()
    assert app.model.to_view()["status"]["level"] == "checking"  # Start is disabled at this level
    gate.set()
    t.join(5)
    assert app.model.to_view()["status"]["level"] == "green"


def test_red_health_runs_transcript_only(tmp_path):
    env = ReportEnv()
    app = make_guided(tmp_path, env, health=RED)
    started(app)
    app.wait_until_done(10)
    assert env.sessions == [] and app._guide is None  # LiveGuide.begin never ran
    v = app.model.to_view()
    assert v["transcript_only"] is True
    assert [t["speaker"] for t in v["transcript"]] == ["client"]  # pipeline ran
    app.end_call()


def test_idle_monitor_started_after_startup_and_restarts_after_call(tmp_path):
    env = ReportEnv()
    app = make_guided(tmp_path, env)
    app._health_fn = None  # real wiring: the app builds a HealthMonitor
    app._check_health = lambda: GREEN
    app.startup().join(5)
    mon = app._monitor
    assert mon is not None and mon._thread is not None and mon._thread.is_alive()
    app.start_call("")
    assert mon._thread is None  # stopped for the call
    mon.report(CallResult(True, "x", None, None))  # safe while the idle loop is stopped
    app.end_call()
    assert mon._thread is not None and mon._thread.is_alive()
    mon.stop()


def _queue_old_call(app, text):
    from oncall_copilot.session.models import Segment
    old = app.store.new_call("old ticket")
    app.store.append_segment(old, Segment("client", 0.0, 1.0, text))
    app.store.save_state(old)
    app.store.mark_report_pending(old.call_id)
    return old


def test_startup_retries_queued_reports_once_green(tmp_path):
    env = ReportEnv()
    app = make_guided(tmp_path, env)
    old = _queue_old_call(app, "login fails")
    app.startup().join(5)
    d = app.store.call_dir(old.call_id)
    assert wait_for(lambda: (d / "report.md").exists() and app.store.pending_reports() == [])
    assert len(env.report_prompts) == 1 and "login fails" in env.report_prompts[0]
    v = app.model.to_view()
    assert v["mode"] == "idle" and v["post"]["email"] == ""  # panel untouched


def test_startup_retry_skipped_when_nothing_queued_or_not_green(tmp_path):
    env = ReportEnv()
    app = make_guided(tmp_path, env)  # nothing queued: no tokens
    app.startup().join(5)
    time.sleep(0.3)
    assert env.report_prompts == []
    env2 = ReportEnv()
    (tmp_path / "b").mkdir()
    app2 = make_guided(tmp_path / "b", env2, health=RED)
    _queue_old_call(app2, "x")
    app2.startup().join(5)
    time.sleep(0.3)
    assert env2.report_prompts == [] and app2.store.pending_reports() != []


def test_late_segment_from_ended_call_never_reaches_next_call(tmp_path):
    from oncall_copilot.session.models import Segment
    app = make_app(tmp_path, False)
    app.startup().join(5)
    app.start_call("a")
    app.wait_until_done(20)
    first = app._cs
    app.end_call()
    app.start_call("b")
    app.wait_until_done(20)
    before = app.model.to_view()["transcript"]
    app._on_segment(first, Segment("client", 9.0, 10.0, "late words"))  # worker outlived stop()
    assert app.model.to_view()["transcript"] == before
    assert first.segments[-1].text == "late words"  # still kept in its own call's transcript
    app.end_call()


def test_device_change_notice_is_transient(tmp_path):
    app = make_app(tmp_path, False)
    now = [0.0]
    app.model._clock = lambda: now[0]
    app.startup().join(5)
    app.start_call("")
    app._pipeline._on_notice("Audio device changed")  # what the capture thread calls
    assert app.model.to_view()["cue"] == "Audio device changed"
    now[0] += 6
    assert app.model.to_view()["cue"] is None
    app.end_call()


def test_empty_call_gets_stub_report_and_no_claude_call(tmp_path):
    env = ReportEnv()
    app = make_guided(tmp_path, env, client_text="")  # nothing intelligible was said
    started(app)
    app.end_call()
    assert wait_for(lambda: post(app)["summary"] == "No speech was captured on this call.")
    assert env.report_prompts == [] and app.store.pending_reports() == []
    assert (app.store.call_dir(app._post_cs.call_id) / "report.md").exists()


def test_empty_call_stub_even_when_claude_unavailable(tmp_path):
    env = ReportEnv()
    app = make_guided(tmp_path, env, health=RED, client_text="")
    app._root = None  # no guidance at all: transcript-only install
    started(app)
    app.end_call()
    assert wait_for(lambda: post(app)["summary"] == "No speech was captured on this call.")
    assert post(app)["report_pending"] is False


def test_wav_tee_keeps_the_live_flag(tmp_path):
    from oncall_copilot.app import _WavTee

    class Live:
        speaker, live = "client", True

        def frames(self):
            return iter(())

        def close(self):
            pass

    tee = _WavTee(Live(), tmp_path / "x.wav")
    assert tee.live is True
    tee.close()
