import sys
from pathlib import Path

from oncall_copilot import config as cfg
from oncall_copilot.app import SPEECH_UNAVAILABLE_CUE, App
from oncall_copilot.brain.health import HealthStatus, Level
from oncall_copilot.config import load_settings
from oncall_copilot.session.store import CallStore

ROOT = Path(__file__).resolve().parents[1]
GREEN = HealthStatus(Level.GREEN, "Connected")


def _settings(tmp_path):
    s = load_settings(ROOT)
    s.paths.data_dir = tmp_path / "data"
    return s


def test_missing_key_shows_speech_unavailable_and_turns_answer_off(tmp_path):
    s = _settings(tmp_path)

    def no_key(_s):
        raise RuntimeError("no ElevenLabs key")

    app = App(s, store=CallStore(s.paths.data_dir), engine_factory=no_key,
              health_fn=lambda: GREEN)
    app.startup().join(5)
    app.start_call("ticket")
    assert app.model.to_view()["cue"] == SPEECH_UNAVAILABLE_CUE == (
        "Speech unavailable — Set ELEVENLABS_API_KEY and restart")
    assert app.model.to_view()["guidance"] == "off"
    app.end_call()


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
