import importlib.util
from pathlib import Path

from oncall_copilot.config import load_settings
from oncall_copilot.stt import make_engine, model_dir

ROOT = Path(__file__).resolve().parents[2]


def test_make_engine_uses_model_dir(tmp_path, monkeypatch):
    import oncall_copilot.stt.sherpa_streaming as ss
    seen = {}

    class Spy:
        def __init__(self, d, **kw):
            seen["dir"], seen["kw"] = d, kw

    monkeypatch.setattr(ss, "SherpaEngine", Spy)
    s = load_settings(ROOT)
    s.paths.data_dir = tmp_path
    s.stt.endpoint_silence_s, s.stt.max_line_s, s.stt.num_threads = 0.7, 12.0, 3
    assert isinstance(make_engine(s), Spy)
    assert seen["dir"] == model_dir(s) == tmp_path / "models" / s.stt.model
    assert seen["kw"] == {"endpoint_silence_s": 0.7, "max_line_s": 12.0, "num_threads": 3}


def test_no_whisper_modules_left():
    for name in ("openvino_whisper", "faster_whisper"):
        assert importlib.util.find_spec(f"oncall_copilot.stt.{name}") is None
