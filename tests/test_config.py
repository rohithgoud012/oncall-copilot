from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from oncall_copilot.config import StageCfg, load_settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _copy_with(tmp_path, mutate):
    data = yaml.safe_load((PROJECT_ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))
    mutate(data)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "settings.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


def test_defaults_match_spec(tmp_path):
    s = load_settings(PROJECT_ROOT)
    assert s.gates.min_words == 4 and s.gates.min_gap_s == 6 and s.gates.quiet_s == 1.0
    assert s.gates.rotation_turns == 25 and s.gates.deep_cooldown_s == 60
    st = s.claude.stages
    assert (st["live"].model, st["live"].effort) == ("haiku", "low")
    assert (st["deep"].model, st["deep"].effort) == ("sonnet", "low")
    assert (st["report"].model, st["report"].effort) == ("sonnet", "medium")
    assert (st["ping"].model, st["ping"].effort) == ("haiku", "low")
    assert [st[k].timeout_s for k in ("live", "deep", "report", "ping")] == [20, 90, 180, 30]
    assert s.claude.cli == ["claude"]
    assert s.timers.idle_auth_check_s == 600 and s.timers.offline_recheck_s == 30
    assert s.timers.end_call_suggest_s == 45
    assert s.audio.keep_audio is False
    assert s.paths.data_dir.name == "OnCallCopilot"


def test_data_dir_uses_appdata(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert load_settings(PROJECT_ROOT).paths.data_dir == tmp_path / "OnCallCopilot"


def test_stagecfg_positional():
    assert StageCfg("haiku", "low", 30).timeout_s == 30


@pytest.mark.parametrize("model", ["opus", "claude-opus-4", "gpt-4"])
def test_bad_model_rejected(tmp_path, model):
    _copy_with(tmp_path, lambda d: d["claude"]["stages"]["live"].update(model=model))
    with pytest.raises(ValidationError):
        load_settings(tmp_path)


def test_full_model_id_accepted(tmp_path):
    _copy_with(tmp_path, lambda d: d["claude"]["stages"]["live"].update(model="claude-haiku-4-5"))
    assert load_settings(tmp_path).claude.stages["live"].model == "claude-haiku-4-5"


def test_unknown_key_rejected(tmp_path):
    _copy_with(tmp_path, lambda d: d["stt"].update(bogus=1))
    with pytest.raises(ValidationError):
        load_settings(tmp_path)


def test_unknown_stage_field_rejected(tmp_path):
    _copy_with(tmp_path, lambda d: d["claude"]["stages"]["live"].update(bogus=1))
    with pytest.raises(ValidationError):
        load_settings(tmp_path)


def test_gate_and_hotkey_defaults_match_spec():
    from oncall_copilot.brain.gates import DEFAULT_BACKCHANNEL
    from oncall_copilot.config import Settings

    s = load_settings(PROJECT_ROOT)
    assert s.ui.hotkey == "ctrl+shift+space"
    assert s.gates.backchannels == list(DEFAULT_BACKCHANNEL)
    bare = Settings.model_validate({"claude": {"stages": {
        k: {"model": "haiku", "effort": "low", "timeout_s": 1}
        for k in ("live", "deep", "report", "ping")}}})
    assert bare.ui.hotkey == "ctrl+shift+space"
    assert bare.gates.backchannels == list(DEFAULT_BACKCHANNEL)


def test_defaults_for_streaming_and_manual_answer():
    s = load_settings(PROJECT_ROOT)
    assert s.stt.endpoint_silence_s == 1.0 and s.stt.max_line_s == 20.0
    assert s.stt.scribe_model == "scribe_v2_realtime" and s.stt.language == "en"
    assert s.gates.auto_answer is False
    assert s.ui.width == 900


@pytest.mark.parametrize("key", ["backend", "model", "num_threads", "device"])
def test_old_local_speech_keys_rejected(tmp_path, key):
    _copy_with(tmp_path, lambda d: d["stt"].__setitem__(key, "x"))
    with pytest.raises(ValidationError):
        load_settings(tmp_path)


def test_old_vad_section_rejected(tmp_path):
    _copy_with(tmp_path, lambda d: d.__setitem__("vad", {"threshold": 0.5}))
    with pytest.raises(ValidationError):
        load_settings(tmp_path)
