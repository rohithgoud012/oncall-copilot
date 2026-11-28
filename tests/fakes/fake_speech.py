"""Deterministic streaming speech engine keyed on frame amplitude, plus a WAV helper."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from oncall_copilot.stt.base import SpeechEvent

RATE = 16000
FINAL_SILENCE_S = 0.5
WORD_S = 0.25  # one more word revealed per this much speech


def tone_wav(path: Path, parts: list[tuple[float, float]]) -> Path:
    """parts: (amplitude, seconds) chunks; amplitude 0 is silence."""
    chunks = [np.full(int(RATE * s), a, dtype=np.float32) for a, s in parts]
    pcm = (np.concatenate(chunks) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    return path


class ScriptedStream:
    def __init__(self, lines: dict[float, str]):
        self._lines = lines
        self._reset()

    def _reset(self) -> None:
        self._words: list[str] | None = None
        self._start = 0.0
        self._speech_s = 0.0
        self._silence_s = 0.0
        self._shown = 0
        self._end = 0.0

    def accept(self, pcm: np.ndarray, t: float) -> list[SpeechEvent]:
        dur = len(pcm) / RATE
        self._end = t + dur
        amp = round(float(np.abs(pcm).max()), 1) if len(pcm) else 0.0
        text = self._lines.get(amp) if amp else None
        if text is not None:
            if self._words is None:
                self._words, self._start = text.split(), t
            self._silence_s = 0.0
            self._speech_s += dur
            n = min(len(self._words), int(self._speech_s / WORD_S) + 1)
            if n != self._shown:
                self._shown = n
                return [SpeechEvent("partial", " ".join(self._words[:n]), self._start, self._end)]
            return []
        if self._words is None:
            return []
        self._silence_s += dur
        if self._silence_s >= FINAL_SILENCE_S:
            return self.flush()
        return []

    def flush(self) -> list[SpeechEvent]:
        if self._words is None:
            return []
        ev = SpeechEvent("final", " ".join(self._words[:max(self._shown, 1)]),
                         self._start, self._end)
        self._reset()
        return [ev]


class ScriptedEngine:
    def __init__(self, lines: dict[float, str]):
        self._lines = lines

    def new_stream(self) -> ScriptedStream:
        return ScriptedStream(self._lines)
