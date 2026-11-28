"""Two audio sources -> speaker-labelled, time-ordered transcript segments.

One capture thread per source feeds a VAD segmenter; finished utterances go to a
single transcription worker. The worker releases utterances in end-time order:
an utterance waits until every still-running source has advanced past its end.
A mic (engineer) utterance also waits until the client channel is far enough past
it that any overlapping client utterance has been cut, and that client audio is
transcribed first, so the echo filter can compare the two. A source that stops
delivering frames for MAX_HOLD_S no longer holds anything back.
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
from oncall_copilot.audio.echo import OVERLAP_S, is_echo
from oncall_copilot.audio.vad import Segmenter, Utterance, VoiceDetector
from oncall_copilot.session.models import Segment, Speaker
from oncall_copilot.stt.base import SpeechEngine, SpeechEvent, SpeechStream, Transcriber
from oncall_copilot.stt.junk import clean_final

_log = logging.getLogger(__name__)
DEVICE_NOTICE = "Audio device changed"
MAX_HOLD_S = 3.0
ECHO_WINDOW_S = 30.0
PARTIAL_MIN_GAP_S = 0.2  # at most 5 partial updates per second per speaker
LAG_WARN_S = 2.0  # report when transcription trails the audio by more than this
QUEUE_WARN_S = 10.0  # log when this much audio is waiting to be transcribed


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
        self._last_advance: dict[int, float] = {}  # source index -> clock() of its last frame
        self._speaker: dict[int, Speaker] = {}  # source index -> who it carries
        self._speech_start: dict[int, float | None] = {}  # utterance being built, if any
        self._active: set[int] = set()
        self._pre: dict[int, str] = {}  # heap seq -> client text transcribed early (echo check)
        self._queued_s = 0.0  # seconds of audio waiting in the heap
        self._queue_warned = False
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
                        self._advance(idx, frame.t + len(frame.pcm) / TARGET_RATE,
                                      speaker, seg.speech_start)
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
                    self._advance(idx, None, speaker, None)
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

    def _advance(self, idx: int, t: float | None, speaker: Speaker | None,
                 speech_start: float | None) -> None:
        with self._cv:
            if t is not None:
                self._mark[idx] = t
                self._last_advance[idx] = self._clock()
            if speaker is not None:
                self._speaker[idx] = speaker
            self._speech_start[idx] = speech_start
            self._cv.notify_all()

    def _enqueue(self, utt: Utterance) -> None:
        with self._cv:
            heapq.heappush(self._heap, (utt.end, next(self._seq), utt, self._clock()))
            self._queued_s += utt.end - utt.start
            if self._queued_s > QUEUE_WARN_S and not self._queue_warned:
                self._queue_warned = True
                _log.warning("transcription is falling behind: %.1f s of audio waiting",
                             self._queued_s)
            self._cv.notify_all()

    # -- transcription side ------------------------------------------------
    def _caught_up(self, i: int, utt: Utterance) -> bool:
        mark = self._mark.get(i, 0.0)
        if utt.speaker == "engineer" and self._speaker.get(i) == "client":
            # Any client utterance overlapping this mic one must already be cut.
            start = self._speech_start.get(i)
            return (mark >= utt.end + self._silence_ms / 1000 + OVERLAP_S
                    and (start is None or start >= utt.end + OVERLAP_S))
        return mark >= utt.end

    def _ready(self) -> bool:
        _, _, utt, queued = self._heap[0]
        if not self._active:
            return True
        now = self._clock()
        # Safety cap: a source that advances but never satisfies the hold cannot block forever.
        cap = self._max_hold + (self._max_utterance_ms + self._silence_ms) / 1000 + OVERLAP_S
        if now - queued >= cap:
            return True
        for i in self._active:
            if self._caught_up(i, utt):
                continue
            if now - max(self._last_advance.get(i, queued), queued) >= self._max_hold:
                continue  # stalled source: it no longer holds the transcript back
            return False
        return True

    def _next_utterance(self) -> tuple[int, Utterance] | None:
        with self._cv:
            while True:
                if self._heap and self._ready():
                    _, seq, utt, _ = heapq.heappop(self._heap)
                    self._queued_s = max(0.0, self._queued_s - (utt.end - utt.start))
                    if self._queued_s <= QUEUE_WARN_S / 2:
                        self._queue_warned = False
                    return seq, utt
                if not self._heap and (self._stop.is_set() or not self._active):
                    return None
                self._cv.wait(0.1)

    def _work(self) -> None:
        while True:
            item = self._next_utterance()
            if item is None:
                break
            try:
                self._handle(*item)
            except Exception:
                _log.exception("transcription failed; continuing")

    def _transcribe_client(self, utt: Utterance) -> str:
        text = self._transcriber.transcribe(utt.audio, self._vocab).strip()
        if text:
            self._client_recent.append(Segment(utt.speaker, utt.start, utt.end, text))
            while self._client_recent and self._client_recent[0].end < utt.end - ECHO_WINDOW_S:
                self._client_recent.popleft()
        return text

    def _transcribe_overlapping_client(self, mic: Utterance) -> None:
        """Transcribe queued client utterances that overlap `mic` ahead of their turn,
        so the echo check sees them. Their segments are still emitted in end order."""
        with self._cv:
            todo = [(seq, u) for _, seq, u, _ in self._heap
                    if u.speaker == "client" and seq not in self._pre
                    and u.start < mic.end + OVERLAP_S and u.end > mic.start - OVERLAP_S]
        for seq, u in sorted(todo, key=lambda x: x[1].end):
            try:
                self._pre[seq] = self._transcribe_client(u)
            except Exception:
                _log.exception("early client transcription failed; retried in order")

    def _handle(self, seq: int, utt: Utterance) -> None:
        if utt.speaker == "client":
            text = self._pre.pop(seq, None)
            if text is None:
                text = self._transcribe_client(utt)
            if text:
                self._on_segment(Segment(utt.speaker, utt.start, utt.end, text))
            return
        self._transcribe_overlapping_client(utt)
        text = self._transcriber.transcribe(utt.audio, self._vocab).strip()
        if not text:
            return
        seg = Segment(utt.speaker, utt.start, utt.end, text)
        if is_echo(seg, list(self._client_recent)):
            _log.info("dropped echo: %r", text)
            return
        self._on_segment(seg)


class _Channel:
    """Per-source streaming state, touched only by that source's thread."""

    def __init__(self, stream: SpeechStream, detector: VoiceDetector):
        self.stream = stream
        self.detector = detector
        self.speaker: Speaker | None = None
        self.speaking = False
        self.voice_seen = False
        self.shown = False  # a non-empty partial is on screen
        self.pending = ""  # latest partial text not yet delivered
        self.last_sent = ""
        self.last_sent_at = float("-inf")


class LivePipeline:
    """One thread per audio source, each with its own streaming recogniser stream.

    Partial words go out as they arrive (throttled); each finished line passes the
    junk guard and, for the engineer, the echo check against the client's recent
    finals and the client's current partial, then is emitted as a segment.
    """

    def __init__(
        self,
        sources: list[AudioSource],
        engine: SpeechEngine,
        *,
        on_partial: Callable[[Speaker, str], None],
        on_segment: Callable[[Segment], None],
        on_speaking: Callable[[Speaker, bool], None],
        on_notice: Callable[[str], None],
        on_lag: Callable[[float], None] = lambda s: None,
        lag_now: Callable[[], float] | None = None,
        detector_factory: Callable[[], VoiceDetector] | None = None,
        retry_delay_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if detector_factory is None:
            from oncall_copilot.audio.vad import SileroDetector
            detector_factory = SileroDetector
        self._sources = sources
        self._engine = engine
        self._on_partial = on_partial
        self._on_segment = on_segment
        self._on_speaking = on_speaking
        self._on_notice = on_notice
        self._on_lag = on_lag
        self._lag_now = lag_now
        self._detector_factory = detector_factory
        self._retry_delay = retry_delay_s
        self._clock = clock
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()  # guards the client echo state and lag
        self._client_recent: deque[Segment] = deque()
        self._client_partial: Segment | None = None
        self._lag: dict[int, float] = {}
        self._lag_reported = 0.0

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        for i, src in enumerate(self._sources):
            t = threading.Thread(target=self._capture, args=(i, src),
                                 name=f"live-{i}", daemon=True)
            self._threads.append(t)
            t.start()

    def wait_until_done(self, timeout: float | None = None) -> None:
        """Block until every source is exhausted (WAV replay and tests; live sources
        never finish on their own)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        for t in self._threads:
            t.join(None if deadline is None else max(0.0, deadline - time.monotonic()))

    def stop(self) -> None:
        self._stop.set()
        for src in self._sources:
            try:
                src.close()
            except Exception:
                _log.exception("source close failed")
        for t in self._threads:
            t.join(timeout=5)

    # -- capture thread ----------------------------------------------------
    def _capture(self, idx: int, src: AudioSource) -> None:
        ch = _Channel(self._engine.new_stream(), self._detector_factory())
        in_outage = False  # notify once per outage, again only after a recovery
        try:
            while not self._stop.is_set():
                try:
                    for frame in src.frames():
                        in_outage = False
                        ch.speaker = frame.speaker
                        end = frame.t + len(frame.pcm) / TARGET_RATE
                        if ch.detector.is_speech(frame.pcm):
                            ch.voice_seen = True
                        self._handle(ch, ch.stream.accept(frame.pcm, frame.t))
                        self._check_lag(idx, end)
                        if self._stop.is_set():
                            break
                    break  # source exhausted or closed
                except Exception as e:
                    if self._stop.is_set():
                        break
                    _log.warning("audio source %d failed: %r", idx, e)
                    self._finish(ch)  # never leave a stuck partial or "speaking" flag
                    if not in_outage:
                        in_outage = True
                        self._safe(self._on_notice, DEVICE_NOTICE)
                    self._stop.wait(self._retry_delay)
            self._finish(ch)
        except Exception:
            _log.exception("live channel %d crashed", idx)
        finally:
            with self._lock:
                self._lag.pop(idx, None)

    def _finish(self, ch: _Channel) -> None:
        try:
            events = ch.stream.flush()
        except Exception:
            _log.exception("stream flush failed")
            events = []
        self._handle(ch, events)
        self._end_line(ch)  # also clears a dangling partial/flag when nothing finalised

    def _safe(self, fn: Callable, *args) -> None:
        try:
            fn(*args)
        except Exception:
            _log.exception("%s failed", getattr(fn, "__name__", "callback"))

    def _handle(self, ch: _Channel, events: list[SpeechEvent]) -> None:
        for ev in events:
            if ev.kind == "partial":
                self._partial(ch, ev)
            else:
                self._final(ch, ev)
        self._deliver_pending(ch)

    def _partial(self, ch: _Channel, ev: SpeechEvent) -> None:
        if not ev.text.strip() or ch.speaker is None:
            return
        if not ch.speaking:
            ch.speaking = True
            self._safe(self._on_speaking, ch.speaker, True)
        ch.pending = ev.text
        if ch.speaker == "client":
            with self._lock:
                self._client_partial = Segment("client", ev.start, ev.end, ev.text)

    def _deliver_pending(self, ch: _Channel, force: bool = False) -> None:
        if not ch.pending or ch.pending == ch.last_sent or ch.speaker is None:
            return
        now = self._clock()
        if not force and now - ch.last_sent_at < PARTIAL_MIN_GAP_S:
            return
        ch.last_sent, ch.last_sent_at, ch.shown = ch.pending, now, True
        self._safe(self._on_partial, ch.speaker, ch.pending)

    def _final(self, ch: _Channel, ev: SpeechEvent) -> None:
        speaker = ch.speaker
        if speaker is None:
            return
        self._deliver_pending(ch, force=True)
        text, reason = clean_final(ev.text, ch.voice_seen)
        if text is None:
            _log.info("dropped junk (%s): %r", reason, ev.text)
        else:
            seg = Segment(speaker, ev.start, ev.end, text)
            if speaker == "engineer" and self._is_echo(seg):
                _log.info("dropped echo: %r", text)
            else:
                if speaker == "client":
                    self._remember_client(seg)
                self._safe(self._on_segment, seg)
        self._end_line(ch)

    def _end_line(self, ch: _Channel) -> None:
        speaker = ch.speaker
        ch.voice_seen = False
        ch.pending = ch.last_sent = ""
        if speaker is None:
            return
        if ch.shown:
            ch.shown = False
            self._safe(self._on_partial, speaker, "")
        if ch.speaking:
            ch.speaking = False
            self._safe(self._on_speaking, speaker, False)
        if speaker == "client":
            with self._lock:
                self._client_partial = None

    def _remember_client(self, seg: Segment) -> None:
        with self._lock:
            self._client_recent.append(seg)
            while self._client_recent and self._client_recent[0].end < seg.end - ECHO_WINDOW_S:
                self._client_recent.popleft()

    def _is_echo(self, seg: Segment) -> bool:
        with self._lock:
            recent = list(self._client_recent)
            if self._client_partial is not None:
                recent.append(self._client_partial)
        return is_echo(seg, recent)

    def _check_lag(self, idx: int, frame_end: float) -> None:
        if self._lag_now is None:
            return
        lag = self._lag_now() - frame_end
        with self._lock:
            self._lag[idx] = lag if lag > LAG_WARN_S else 0.0
            worst = round(max(self._lag.values()), 1)
            if worst == self._lag_reported:
                return
            self._lag_reported = worst
        self._safe(self._on_lag, worst)
