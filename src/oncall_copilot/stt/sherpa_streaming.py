"""Streaming speech engine on sherpa-onnx (one shared recogniser, one stream per audio source)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from oncall_copilot.stt.acquire import model_files
from oncall_copilot.stt.base import SpeechEvent

_log = logging.getLogger(__name__)
SAMPLE_RATE = 16000


def _sentence_case(text: str) -> str:
    """All-caps model output becomes a lower-case sentence; mixed-case output is left alone."""
    if text.isupper():
        text = text.lower()
        return text[:1].upper() + text[1:]
    return text


class SherpaEngine:
    def __init__(self, model_dir: Path, endpoint_silence_s: float, max_line_s: float,
                 num_threads: int = 2) -> None:
        import sherpa_onnx  # lazy: loading it before OpenVINO Whisper crashes Whisper's load

        f = model_files(model_dir)
        # One recogniser shared by several streams is safe to decode from two threads (Task 1 spike).
        self._rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(f["tokens"]), encoder=str(f["encoder"]), decoder=str(f["decoder"]),
            joiner=str(f["joiner"]), num_threads=num_threads, sample_rate=SAMPLE_RATE,
            decoding_method="greedy_search", provider="cpu", enable_endpoint_detection=True,
            rule1_min_trailing_silence=2.4, rule2_min_trailing_silence=endpoint_silence_s,
            rule3_min_utterance_length=max_line_s)
        _log.info("speech engine ready: %s", Path(model_dir).name)

    def new_stream(self) -> SherpaStream:
        return SherpaStream(self._rec)


class SherpaStream:
    def __init__(self, rec) -> None:
        self._rec = rec
        self._s = rec.create_stream()
        self._last = ""
        self._start = 0.0
        self._end = 0.0

    def _text(self) -> str:
        return _sentence_case(str(self._rec.get_result(self._s)).strip())

    def _decode(self) -> None:
        while self._rec.is_ready(self._s):
            self._rec.decode_stream(self._s)

    def accept(self, pcm: np.ndarray, t: float) -> list[SpeechEvent]:
        end = self._end = t + len(pcm) / SAMPLE_RATE
        self._s.accept_waveform(SAMPLE_RATE, np.ascontiguousarray(pcm, dtype=np.float32))
        self._decode()
        text = self._text()
        events: list[SpeechEvent] = []
        if text and text != self._last:
            if not self._last:
                self._start = t
            self._last = text
            events.append(SpeechEvent("partial", text, self._start, end))
        if self._rec.is_endpoint(self._s):
            if self._last:
                events.append(SpeechEvent("final", self._last, self._start, end))
            self._reset()
        return events

    def flush(self) -> list[SpeechEvent]:
        """Finalize the in-progress line, if any. The stream stays usable afterwards."""
        if not self._last:
            return []
        # Close the old stream's input so the decoder emits the tail, then replace it with a fresh one
        # (input_finished is not cleared by reset, so the old stream cannot take more audio).
        self._s.accept_waveform(SAMPLE_RATE, np.zeros(int(0.8 * SAMPLE_RATE), np.float32))
        self._s.input_finished()
        self._decode()
        text = self._text() or self._last
        ev = SpeechEvent("final", text, self._start, self._end)
        self._s = self._rec.create_stream()
        self._last = ""
        return [ev]

    def _reset(self) -> None:
        self._rec.reset(self._s)
        self._last = ""
