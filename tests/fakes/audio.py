"""Audio test helpers: a WAV writer and an energy-based voice detector."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

RATE = 16000


def write_wav(path: Path, parts: list[tuple[float, float]]) -> Path:
    """parts: (seconds, amplitude) chunks; amplitude 0 is silence."""
    chunks = [np.full(int(RATE * s), a, dtype=np.float32) for s, a in parts]
    pcm = (np.concatenate(chunks) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    return path


class EnergyDetector:
    def is_speech(self, pcm):
        return float(np.abs(pcm).mean()) > 0.05
