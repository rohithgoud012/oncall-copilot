import logging
from pathlib import Path

import pytest

from oncall_copilot.config import load_settings
from oncall_copilot.stt import faster_whisper as fw_mod
from oncall_copilot.stt import make_transcriber
from oncall_copilot.stt import openvino_whisper as ov_mod

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def settings(tmp_path):
    s = load_settings(ROOT)
    s.paths.data_dir = tmp_path
    return s


def test_factory_falls_back_to_cpu_then_faster_whisper(settings, monkeypatch, caplog):
    settings.stt.device = "GPU"
    tried = []

    class BoomOV:
        def __init__(self, model_dir, device):
            tried.append((Path(model_dir).name, device))
            raise RuntimeError(f"no {device}")

    class FakeFW:
        def __init__(self, model):
            tried.append(("fw", model))

    monkeypatch.setattr(ov_mod, "OpenVinoWhisperTranscriber", BoomOV)
    monkeypatch.setattr(fw_mod, "FasterWhisperTranscriber", FakeFW)
    with caplog.at_level(logging.INFO):
        t = make_transcriber(settings)
    assert isinstance(t, FakeFW)
    assert tried == [("whisper-small.en-ov", "GPU"), ("whisper-small.en-ov", "CPU"),
                     ("fw", "whisper-small.en")]
    assert "faster-whisper" in caplog.text


def test_factory_prefers_openvino_gpu(settings, monkeypatch):
    settings.stt.device = "GPU"
    class OkOV:
        def __init__(self, model_dir, device):
            self.device = device

    monkeypatch.setattr(ov_mod, "OpenVinoWhisperTranscriber", OkOV)
    assert make_transcriber(settings).device == "GPU"


def test_factory_cpu_when_gpu_fails(settings, monkeypatch):
    settings.stt.device = "GPU"
    class GpuBadOV:
        def __init__(self, model_dir, device):
            if device == "GPU":
                raise RuntimeError("no gpu")
            self.device = device

    monkeypatch.setattr(ov_mod, "OpenVinoWhisperTranscriber", GpuBadOV)
    assert make_transcriber(settings).device == "CPU"


def test_factory_default_is_openvino_cpu_only(settings, monkeypatch):
    tried = []

    class BoomOV:
        def __init__(self, model_dir, device):
            tried.append(device)
            raise RuntimeError(f"no {device}")

    monkeypatch.setattr(ov_mod, "OpenVinoWhisperTranscriber", BoomOV)
    monkeypatch.setattr(fw_mod, "FasterWhisperTranscriber", lambda m: "fw")
    assert make_transcriber(settings) == "fw"
    assert tried == ["CPU"]  # CPU device and CPU fallback: tried once
