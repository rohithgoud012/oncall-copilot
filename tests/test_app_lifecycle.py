import wave

import numpy as np

from oncall_copilot.app import App
from oncall_copilot.audio.capture import WavFileSource
from oncall_copilot.brain.health import HealthStatus, Level
from oncall_copilot.config import load_settings
from oncall_copilot.session.store import CallStore
from tests.audio.test_pipeline import EnergyDetector, FakeTranscriber, write_wav

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def make_app(tmp_path, keep_audio, transcriber_factory=None, health=None):
    s = load_settings(ROOT)
    s.paths.data_dir = tmp_path / "data"
    s.audio.keep_audio = keep_audio
    client = write_wav(tmp_path / "c.wav", [(1.0, 0.3), (1.5, 0.0)])
    eng = write_wav(tmp_path / "e.wav", [(1.8, 0.0), (1.0, 0.6), (0.7, 0.0)])
    tr = FakeTranscriber({0.3: "sync is failing", 0.6: "checking now"})
    return App(
        s,
        store=CallStore(s.paths.data_dir),
        sources_factory=lambda _s: [WavFileSource(client, "client"),
                                    WavFileSource(eng, "engineer")],
        transcriber_factory=transcriber_factory or (lambda _s: tr),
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
    assert view["mode"] == "idle"


def test_live_transcript_reaches_drawer(tmp_path):
    app = make_app(tmp_path, False)
    app.startup().join(5)
    app.start_call("")
    app.wait_until_done(20)
    v = app.model.to_view()
    assert v["mode"] == "live"
    assert [t["speaker"] for t in v["drawer"]["transcript"]] == ["client", "engineer"]
    app.end_call()


def test_transcriber_failure_keeps_app_usable(tmp_path):
    def boom(_s):
        raise RuntimeError("no backend")

    app = make_app(tmp_path, False, transcriber_factory=boom)
    app.startup().join(5)
    app.start_call("")
    v = app.model.to_view()
    assert v["mode"] == "live" and v["cue"] == "Speech model unavailable"
    app.end_call()
    assert app.model.to_view()["mode"] == "idle"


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
    assert app.model.to_view()["mode"] == "idle"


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
    tr = FakeTranscriber({0.3: "a", 0.6: "b"})

    def slow(_s):
        gate.wait(10)
        return tr

    app = make_app(tmp_path, False, transcriber_factory=slow)
    t = threading.Thread(target=app.start_call, args=("",))
    t.start()
    for _ in range(100):
        if app.model.to_view()["cue"] == "Loading speech model...":
            break
        threading.Event().wait(0.05)
    assert app.model.to_view()["cue"] == "Loading speech model..."
    app.end_call()  # must not block on the load
    assert app.model.to_view()["mode"] == "idle"
    gate.set()
    t.join(5)
    assert app.model.to_view()["mode"] == "idle"


def test_fix_cue_cleared_when_health_turns_green(tmp_path):
    app = make_app(tmp_path, False,
                   health=lambda: HealthStatus(Level.RED, "Not signed in", "Run login"))
    app.startup().join(5)
    assert app.model.to_view()["cue"] == "Run login"
    app._on_health_change(HealthStatus(Level.GREEN, "Connected"))
    assert app.model.to_view()["cue"] is None


def test_vad_settings_reach_segmenter(tmp_path, monkeypatch):
    import oncall_copilot.audio.pipeline as pm
    seen = []
    real = pm.Segmenter
    monkeypatch.setattr(pm, "Segmenter", lambda d, s, m: (seen.append((s, m)), real(d, s, m))[1])
    app = make_app(tmp_path, False)
    app.settings.vad.silence_ms = 321
    app.settings.vad.max_utterance_ms = 4321
    run_call(app)
    assert (321, 4321) in seen
