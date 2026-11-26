"""Two audio sources -> speaker-labelled, time-ordered transcript segments.

One capture thread per source feeds a VAD segmenter; finished utterances go to a
single transcription worker. The worker releases utterances in end-time order:
an utterance waits until every still-running source has advanced past its end
(or MAX_HOLD_S passes, so a stalled source cannot block the transcript).
"""
from __future__ import annotations

import heapq
import itertools
import logging
import threading
import time
from collections import deque
from typing import Callable

from oncall_copilot.audio.capture import TARGET_RATE, AudioSource
from oncall_copilot.audio.echo import is_echo
from oncall_copilot.audio.vad import Segmenter, Utterance, VoiceDetector
from oncall_copilot.session.models import Segment, Speaker
from oncall_copilot.stt.base import Transcriber

_log = logging.getLogger(__name__)
DEVICE_NOTICE = "Audio device changed"
MAX_HOLD_S = 3.0
ECHO_WINDOW_S = 30.0


class TranscriptPipeline:
    def __init__(
        self,
        sources: list[AudioSource],
        detector_factory: Callable[[], VoiceDetector],
        transcriber: Transcriber,
        vocab_hint: str,
        on_segment: Callable[[Segment], None],
        on_speaking: Callable[[Speaker, bool], None],
        on_notice: Callable[[str], None],
        retry_delay_s: float = 1.0,
        max_hold_s: float = MAX_HOLD_S,
        clock: Callable[[], float] = time.monotonic,
        silence_ms: int = 600,
        max_utterance_ms: int = 15000,
    ):
        self._silence_ms = silence_ms
        self._max_utterance_ms = max_utterance_ms
        self._sources = sources
        self._detector_factory = detector_factory
        self._transcriber = transcriber
        self._vocab = vocab_hint
        self._on_segment = on_segment
        self._on_speaking = on_speaking
        self._on_notice = on_notice
        self._retry_delay = retry_delay_s
        self._max_hold = max_hold_s
        self._clock = clock
        self._stop = threading.Event()
        self._cv = threading.Condition()
        self._heap: list[tuple[float, int, Utterance, float]] = []
        self._seq = itertools.count()
        self._mark: dict[int, float] = {}  # source index -> latest frame end time
        self._active: set[int] = set()
        self._threads: list[threading.Thread] = []
        self._worker: threading.Thread | None = None
        self._client_recent: deque[Segment] = deque()

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        self._active = set(range(len(self._sources)))
        self._worker = threading.Thread(target=self._work, name="stt-worker", daemon=True)
        self._worker.start()
        for i, src in enumerate(self._sources):
            t = threading.Thread(target=self._capture, args=(i, src),
                                 name=f"capture-{i}", daemon=True)
            self._threads.append(t)
            t.start()

    def wait_until_done(self, timeout: float | None = None) -> None:
        """Block until all sources are exhausted and everything is transcribed
        (WAV replay and tests; live sources never finish on their own)."""
        deadline = None if timeout is None else time.monotonic() + timeout

        def left() -> float | None:
            return None if deadline is None else max(0.0, deadline - time.monotonic())

        for t in self._threads:
            t.join(left())
        if self._worker:
            self._worker.join(left())

    def stop(self) -> None:
        self._stop.set()
        for src in self._sources:
            try:
                src.close()
            except Exception:
                _log.exception("source close failed")
        with self._cv:
            self._cv.notify_all()
        for t in self._threads:
            t.join(timeout=5)
        if self._worker:
            self._worker.join(timeout=30)

    # -- capture side ------------------------------------------------------
    def _capture(self, idx: int, src: AudioSource) -> None:
        seg = Segmenter(self._detector_factory(), self._silence_ms, self._max_utterance_ms)
        speaker: Speaker | None = None
        speaking = False
        in_outage = False  # notify once per outage, again only after a recovery
        try:
            while not self._stop.is_set():
                try:
                    for frame in src.frames():
                        in_outage = False
                        speaker = frame.speaker
                        for utt in seg.push(frame):
                            self._enqueue(utt)
                        if seg.in_speech != speaking:
                            speaking = seg.in_speech
                            self._notify_speaking(speaker, speaking)
                        self._advance(idx, frame.t + len(frame.pcm) / TARGET_RATE)
                        if self._stop.is_set():
                            break
                    break  # source exhausted or closed
                except Exception as e:
                    if self._stop.is_set():
                        break
                    _log.warning("audio source %d failed: %r", idx, e)
                    # never leave a stuck "speaking" flag or a half-built utterance
                    for utt in seg.flush():
                        self._enqueue(utt)
                    if speaking and speaker is not None:
                        speaking = False
                        self._notify_speaking(speaker, False)
                    if not in_outage:
                        in_outage = True
                        try:
                            self._on_notice(DEVICE_NOTICE)
                        except Exception:
                            _log.exception("on_notice failed")
                    self._stop.wait(self._retry_delay)
            for utt in seg.flush():
                self._enqueue(utt)
            if speaking and speaker is not None:
                self._notify_speaking(speaker, False)
        finally:
            with self._cv:
                self._active.discard(idx)
                self._cv.notify_all()

    def _notify_speaking(self, speaker: Speaker, flag: bool) -> None:
        try:
            self._on_speaking(speaker, flag)
        except Exception:
            _log.exception("on_speaking failed")

    def _advance(self, idx: int, t: float) -> None:
        with self._cv:
            self._mark[idx] = t
            self._cv.notify_all()

    def _enqueue(self, utt: Utterance) -> None:
        with self._cv:
            heapq.heappush(self._heap, (utt.end, next(self._seq), utt, self._clock()))
            self._cv.notify_all()

    # -- transcription side ------------------------------------------------
    def _ready(self) -> bool:
        end, _, _, queued = self._heap[0]
        if not self._active or self._clock() - queued >= self._max_hold:
            return True
        return all(self._mark.get(i, 0.0) >= end for i in self._active)

    def _next_utterance(self) -> Utterance | None:
        with self._cv:
            while True:
                if self._heap and self._ready():
                    return heapq.heappop(self._heap)[2]
                if not self._heap and (self._stop.is_set() or not self._active):
                    return None
                self._cv.wait(0.1)

    def _work(self) -> None:
        while True:
            utt = self._next_utterance()
            if utt is None:
                break
            try:
                self._handle(utt)
            except Exception:
                _log.exception("transcription failed; continuing")

    def _handle(self, utt: Utterance) -> None:
        text = self._transcriber.transcribe(utt.audio, self._vocab).strip()
        if not text:
            return
        seg = Segment(utt.speaker, utt.start, utt.end, text)
        if utt.speaker == "client":
            self._client_recent.append(seg)
            while self._client_recent and self._client_recent[0].end < utt.end - ECHO_WINDOW_S:
                self._client_recent.popleft()
        elif is_echo(seg, list(self._client_recent)):
            _log.info("dropped echo: %r", text)
            return
        self._on_segment(seg)
