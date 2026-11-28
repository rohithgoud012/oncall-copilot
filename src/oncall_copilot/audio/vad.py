"""Voice-activity detection."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from oncall_copilot.audio.capture import TARGET_RATE

_MODEL_PATH = Path(__file__).with_name("silero_vad.onnx")
_WINDOW = 512  # Silero v5 chunk size at 16 kHz
_CONTEXT = 64  # samples of previous audio prepended to each chunk


class VoiceDetector(Protocol):
    def is_speech(self, pcm: np.ndarray) -> bool: ...


class SileroDetector:
    """Official Silero VAD (v5) ONNX model run directly with onnxruntime.

    Frames of any length are buffered into 512-sample windows; the recurrent
    state is kept across calls. A frame is speech if any window completed by
    it (or, when none completed, the last result) crosses the threshold.
    """

    def __init__(self, threshold: float = 0.5):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(_MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.threshold = threshold
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(_CONTEXT, dtype=np.float32)
        self._buf = np.zeros(0, dtype=np.float32)
        self._last = False

    def _infer(self, window: np.ndarray) -> float:
        x = np.concatenate([self._context, window])[None, :]
        out, self._state = self._session.run(
            None,
            {"input": x, "state": self._state, "sr": np.array(TARGET_RATE, dtype=np.int64)},
        )
        self._context = window[-_CONTEXT:]
        return float(out[0][0])

    def is_speech(self, pcm: np.ndarray) -> bool:
        self._buf = np.concatenate([self._buf, pcm.astype(np.float32, copy=False)])
        probs = []
        while len(self._buf) >= _WINDOW:
            probs.append(self._infer(self._buf[:_WINDOW]))
            self._buf = self._buf[_WINDOW:]
        if probs:
            self._last = max(probs) >= self.threshold
        return self._last
