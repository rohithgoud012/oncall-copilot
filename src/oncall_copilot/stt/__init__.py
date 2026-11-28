"""Speech-to-text: the streaming sherpa engine, plus the legacy Whisper batch backends."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from oncall_copilot.config import Settings
from oncall_copilot.stt import faster_whisper as _fw
from oncall_copilot.stt import openvino_whisper as _ov
from oncall_copilot.stt.acquire import (
    acquire_sherpa_model, acquire_whisper_model, is_ready, whisper_is_ready)
from oncall_copilot.stt.base import SpeechEngine, SpeechEvent, SpeechStream, Transcriber

__all__ = ["LEGACY_WHISPER_MODEL", "SpeechEngine", "SpeechEvent", "SpeechStream", "Transcriber",
           "ensure_speech_model", "ensure_whisper_model", "make_engine", "make_transcriber",
           "model_dir", "whisper_model_dir"]
_log = logging.getLogger(__name__)

LEGACY_WHISPER_MODEL = "whisper-small.en"  # goes away with the Whisper path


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


# --- legacy Whisper path (removed with the Whisper backends) ---

def whisper_model_dir(s: Settings) -> Path:
    return Path(s.paths.data_dir) / "models" / f"{LEGACY_WHISPER_MODEL}-ov"


def ensure_whisper_model(
    s: Settings, export: Callable[[str, Path], object] = acquire_whisper_model) -> Path:
    """Return the Whisper model directory, fetching/exporting it first only if it is missing."""
    d = whisper_model_dir(s)
    if not whisper_is_ready(d):
        export(LEGACY_WHISPER_MODEL, d)
    return d


def make_transcriber(s: Settings) -> Transcriber:
    """OpenVINO on stt.device, then OpenVINO on fallback_device, then faster-whisper int8 CPU."""
    devices = list(dict.fromkeys([s.stt.device, s.stt.fallback_device]))
    for device in devices:
        try:
            t = _ov.OpenVinoWhisperTranscriber(whisper_model_dir(s), device)
        except Exception as e:
            _log.warning("OpenVINO %s unavailable: %r", device, e)
            continue
        _log.info("STT backend: OpenVINO %s (%s)", device, LEGACY_WHISPER_MODEL)
        return t
    t = _fw.FasterWhisperTranscriber(LEGACY_WHISPER_MODEL)
    _log.info("STT backend: faster-whisper int8 CPU (%s)", LEGACY_WHISPER_MODEL)
    return t
