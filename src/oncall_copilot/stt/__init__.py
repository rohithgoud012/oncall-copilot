"""Speech-to-text backends and the factory that picks the best one that loads."""
from __future__ import annotations

import logging
from pathlib import Path

from oncall_copilot.config import Settings
from oncall_copilot.stt import faster_whisper as _fw
from oncall_copilot.stt import openvino_whisper as _ov
from oncall_copilot.stt.base import Transcriber

__all__ = ["Transcriber", "make_transcriber", "model_dir"]
_log = logging.getLogger(__name__)


def model_dir(s: Settings) -> Path:
    return Path(s.paths.data_dir) / "models" / f"{s.stt.model}-ov"


def make_transcriber(s: Settings) -> Transcriber:
    """OpenVINO on stt.device, then OpenVINO on fallback_device, then faster-whisper int8 CPU."""
    if s.stt.backend == "openvino":
        devices = list(dict.fromkeys([s.stt.device, s.stt.fallback_device]))
        for device in devices:
            try:
                t = _ov.OpenVinoWhisperTranscriber(model_dir(s), device)
            except Exception as e:
                _log.warning("OpenVINO %s unavailable: %r", device, e)
                continue
            _log.info("STT backend: OpenVINO %s (%s)", device, s.stt.model)
            return t
    t = _fw.FasterWhisperTranscriber(s.stt.model)
    _log.info("STT backend: faster-whisper int8 CPU (%s)", s.stt.model)
    return t
