import sys
from pathlib import Path

from oncall_copilot import config as cfg
from oncall_copilot.app import PREPARING_SPEECH, SPEECH_FALLBACK, App
from oncall_copilot.brain.health import HealthStatus, Level
from oncall_copilot.config import load_settings
from oncall_copilot.session.store import CallStore
from oncall_copilot.stt import ensure_whisper_model, whisper_model_dir
from oncall_copilot.stt.acquire import REQUIRED_FILES

ROOT = Path(__file__).resolve().parents[1]


def _settings(tmp_path):
    s = load_settings(ROOT)
    s.paths.data_dir = tmp_path / "data"
    return s


def test_model_exported_once(tmp_path):
    s = _settings(tmp_path)
    calls = []

    def export(model, dest):
        calls.append((model, Path(dest)))
        Path(dest).mkdir(parents=True)
        for f in REQUIRED_FILES:
            (Path(dest) / f).write_bytes(b"x")

    d = ensure_whisper_model(s, export)
    d2 = ensure_whisper_model(s, export)
    assert d == d2 == whisper_model_dir(s)
    assert calls == [("whisper-small.en", whisper_model_dir(s))]


def test_export_failure_falls_back_message(tmp_path):
    s = _settings(tmp_path)

    def boom(model, dest):
        raise RuntimeError("offline")

    app = App(s, store=CallStore(s.paths.data_dir),
              transcriber_factory=lambda _s: object(), model_export=boom,
              health_fn=lambda: HealthStatus(Level.GREEN, "Connected"))
    app.startup().join(5)
    app._get_transcriber()
    assert app.model.to_view()["cue"] == SPEECH_FALLBACK
    assert SPEECH_FALLBACK == "Speech model unavailable \u2014 using CPU fallback"


def test_preparing_cue_shown_during_export_then_cleared(tmp_path):
    s = _settings(tmp_path)
    seen = []
    app_box = []

    def export(model, dest):
        seen.append(app_box[0].model.to_view()["cue"])
        Path(dest).mkdir(parents=True)
        for f in REQUIRED_FILES:
            (Path(dest) / f).write_bytes(b"x")

    app = App(s, store=CallStore(s.paths.data_dir),
              transcriber_factory=lambda _s: object(), model_export=export,
              health_fn=lambda: HealthStatus(Level.GREEN, "Connected"))
    app_box.append(app)
    app._get_transcriber()
    assert seen == [PREPARING_SPEECH] == ["Preparing speech model\u2026"]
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
