import sys
from pathlib import Path

from oncall_copilot import config as cfg
from oncall_copilot.app import PREPARING_SPEECH, SPEECH_UNAVAILABLE_CUE, App
from oncall_copilot.brain.health import HealthStatus, Level
from oncall_copilot.config import load_settings
from oncall_copilot.session.store import CallStore
from oncall_copilot.stt import ensure_speech_model, model_dir

ROOT = Path(__file__).resolve().parents[1]
GREEN = HealthStatus(Level.GREEN, "Connected")


def _settings(tmp_path):
    s = load_settings(ROOT)
    s.paths.data_dir = tmp_path / "data"
    return s


def _fake_model(dest):
    Path(dest).mkdir(parents=True)
    for f in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
        (Path(dest) / f).write_bytes(b"x")
    return Path(dest)


def test_model_fetched_once(tmp_path):
    s = _settings(tmp_path)
    calls = []

    def fetch(name, dest):
        calls.append((name, Path(dest)))
        return _fake_model(dest)

    d = ensure_speech_model(s, fetch)
    d2 = ensure_speech_model(s, fetch)
    assert d == d2 == model_dir(s)
    assert calls == [(s.stt.model, model_dir(s))]


def test_fetch_failure_shows_speech_unavailable(tmp_path):
    s = _settings(tmp_path)

    def boom(name, dest):
        raise RuntimeError("offline")

    app = App(s, store=CallStore(s.paths.data_dir),
              engine_factory=lambda _s: object(), model_fetch=boom,
              health_fn=lambda: GREEN)
    app.startup().join(5)
    app._get_engine()
    assert app.model.to_view()["cue"] == SPEECH_UNAVAILABLE_CUE == (
        "Speech model unavailable — Check the internet connection and restart")


def test_first_run_fetches_model_with_preparing_cue(tmp_path):
    s = _settings(tmp_path)
    seen = []
    app_box = []

    def fetch(name, dest):
        seen.append(app_box[0].model.to_view()["cue"])
        return _fake_model(dest)

    app = App(s, store=CallStore(s.paths.data_dir),
              engine_factory=lambda _s: object(), model_fetch=fetch, health_fn=lambda: GREEN)
    app_box.append(app)
    app._get_engine()
    assert seen == [PREPARING_SPEECH] == ["Preparing speech model\u2026"]
    assert app.model.to_view()["cue"] is None


def test_ready_model_is_not_fetched(tmp_path):
    s = _settings(tmp_path)
    _fake_model(model_dir(s))

    def fetch(name, dest):
        raise AssertionError("must not fetch")

    app = App(s, store=CallStore(s.paths.data_dir),
              engine_factory=lambda _s: object(), model_fetch=fetch, health_fn=lambda: GREEN)
    assert app._get_engine() is not None
    assert app.model.to_view()["cue"] is None


def test_resource_root_frozen_prefers_folder_beside_exe(tmp_path, monkeypatch):
    meipass = tmp_path / "_internal"
    (meipass / "config").mkdir(parents=True)
    (meipass / "config" / "settings.yaml").write_text("x", encoding="utf-8")
    exe_dir = tmp_path / "app"
    exe_dir.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass), raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "oncall-copilot.exe"))
    assert cfg.resource_root() == meipass
    (exe_dir / "config").mkdir()
    (exe_dir / "config" / "settings.yaml").write_text("x", encoding="utf-8")
    assert cfg.resource_root() == exe_dir


def test_resource_root_from_source():
    assert cfg.resource_root() == ROOT


def test_no_speech_model_turns_answer_off(tmp_path):
    s = _settings(tmp_path)

    def boom(name, dest):
        raise RuntimeError("offline")

    app = App(s, store=CallStore(s.paths.data_dir),
              engine_factory=lambda _s: object(), model_fetch=boom,
              health_fn=lambda: GREEN)
    app.startup().join(5)
    app.start_call("ticket")
    assert app.model.to_view()["guidance"] == "off"
    app.end_call()
