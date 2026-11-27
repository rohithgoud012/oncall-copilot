"""Voice-activity detection and utterance segmentation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from oncall_copilot.audio.capture import TARGET_RATE, AudioFrame
from oncall_copilot.session.models import Speaker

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


@dataclass
class Utterance:
    speaker: Speaker
    start: float
    end: float
    audio: np.ndarray


class Segmenter:
    """Cuts a stream of one speaker's frames into utterances."""

    def __init__(self, detector: VoiceDetector, silence_ms: int = 600, max_ms: int = 15000):
        self._detector = detector
        self._silence_s = silence_ms / 1000
        self._max_s = max_ms / 1000
        self._reset()

    def _reset(self) -> None:
        self._frames: list[np.ndarray] = []  # up to and including last speech frame
        self._pending: list[np.ndarray] = []  # trailing silence frames
        self._speaker: Speaker | None = None
        self._start = 0.0
        self._end = 0.0  # end of last speech frame
        self._silence = 0.0

    @property
    def in_speech(self) -> bool:
        return bool(self._frames)

    @property
    def speech_start(self) -> float | None:
        """Start time of the utterance being built, None between utterances."""
        return self._start if self._frames else None

    def _emit(self) -> Utterance:
        utt = Utterance(self._speaker, self._start, self._end, np.concatenate(self._frames))
        self._reset()
        return utt

    def push(self, frame: AudioFrame) -> list[Utterance]:
        dur = len(frame.pcm) / TARGET_RATE
        out: list[Utterance] = []
        if self._detector.is_speech(frame.pcm):
            if not self._frames:
                self._speaker = frame.speaker
                self._start = frame.t
            self._frames.extend(self._pending)
            self._pending = []
            self._frames.append(frame.pcm)
            self._end = frame.t + dur
            self._silence = 0.0
            if self._end - self._start >= self._max_s:
                out.append(self._emit())
        elif self._frames:
            self._pending.append(frame.pcm)
            self._silence += dur
            if self._silence >= self._silence_s - 1e-9:
                out.append(self._emit())
        return out

    def flush(self) -> list[Utterance]:
        return [self._emit()] if self._frames else []
