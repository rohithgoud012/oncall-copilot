"""Speech-to-text: the streaming sherpa-onnx engine and its model."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from oncall_copilot.config import Settings
from oncall_copilot.stt.acquire import acquire_sherpa_model, is_ready
from oncall_copilot.stt.base import SpeechEngine, SpeechEvent, SpeechStream

__all__ = ["SpeechEngine", "SpeechEvent", "SpeechStream", "ensure_speech_model", "make_engine",
           "model_dir"]


def model_dir(s: Settings) -> Path:
    """Where the streaming speech model lives."""
    return Path(s.paths.data_dir) / "models" / s.stt.model


def ensure_speech_model(
    s: Settings, fetch: Callable[[str, Path], Path] = acquire_sherpa_model) -> Path:
    """Return the speech model directory, downloading it first only if it is missing."""
    d = model_dir(s)
    if not is_ready(d):
        fetch(s.stt.model, d)
    return d


def make_engine(s: Settings) -> SpeechEngine:
    from oncall_copilot.stt.sherpa_streaming import SherpaEngine
    return SherpaEngine(model_dir(s), endpoint_silence_s=s.stt.endpoint_silence_s,
                        max_line_s=s.stt.max_line_s, num_threads=s.stt.num_threads)
