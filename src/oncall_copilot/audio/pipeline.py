"""Two audio sources -> speaker-labelled streaming transcript.

Per source, a reader thread only pulls frames off the device into a queue, and a decode
thread feeds them to its own recogniser stream: partial words go out as they arrive, each
finished line becomes a segment (junk and engineer-echo filtered). The recogniser can
stall for hundreds of ms per chunk; the sound card holds only ~60 ms, so reading must
never wait on decoding.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from typing import Callable

from oncall_copilot.audio.capture import TARGET_RATE, AudioSource
from oncall_copilot.audio.echo import is_echo
from oncall_copilot.audio.vad import VoiceDetector
from oncall_copilot.session.models import Segment, Speaker
from oncall_copilot.stt.base import SpeechEngine, SpeechEvent, SpeechStream
from oncall_copilot.stt.junk import clean_final

_log = logging.getLogger(__name__)
DEVICE_NOTICE = "Audio device changed"
ECHO_WINDOW_S = 30.0
PARTIAL_MIN_GAP_S = 0.2  # at most 5 partial updates per second per speaker
LAG_WARN_S = 2.0  # report when transcription trails the audio by more than this
QUEUE_FRAMES = 1000  # ~30 s of 30 ms frames between a reader and its decoder
_POLL_S = 0.1  # how often blocked queue calls re-check stop
_END = object()  # reader -> decoder: the source is exhausted


class _Failed:
    """Reader -> decoder: the source raised (device gone); carries the error."""

    def __init__(self, exc: BaseException):
        self.exc = exc


class _Channel:
    """Per-source streaming state, touched only by that source's decode thread."""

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
    """Per audio source a reader thread and a decode thread with its own recogniser stream.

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
        self._threads: list[threading.Thread] = []  # decode threads
        self._readers: list[threading.Thread] = []
        self._lock = threading.Lock()  # guards the client echo state and lag
        self._client_recent: deque[Segment] = deque()
        self._client_partial: Segment | None = None
        self._lag: dict[int, float] = {}
        self._lag_reported = 0.0

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        for i, src in enumerate(self._sources):
            q: queue.Queue = queue.Queue(maxsize=QUEUE_FRAMES)
            gone = threading.Event()  # the decoder has exited: the reader must not block
            r = threading.Thread(target=self._read, args=(i, src, q, gone),
                                 name=f"live-read-{i}", daemon=True)
            t = threading.Thread(target=self._decode, args=(i, q, gone),
                                 name=f"live-{i}", daemon=True)
            self._readers.append(r)
            self._threads.append(t)
            t.start()
            r.start()

    def wait_until_done(self, timeout: float | None = None) -> None:
        """Block until every source is exhausted and decoded (WAV replay and tests; live
        sources never finish on their own)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        for t in self._threads + self._readers:
            t.join(None if deadline is None else max(0.0, deadline - time.monotonic()))

    def stop(self) -> None:
        self._stop.set()  # readers blocked on a full queue and idle decoders see this
        for src in self._sources:
            try:
                src.close()  # unblocks readers waiting on the device
            except Exception:
                _log.exception("source close failed")
        for t in self._readers + self._threads:
            t.join(timeout=5)

    # -- reader thread: only moves frames from the device to the queue ------
    def _put(self, idx: int, src: AudioSource, q: queue.Queue, item: object,
             state: dict, gone: threading.Event) -> bool:
        """Blocking put (backpressure for WAV sources, never a silent drop). A live source
        that has to wait on a full queue is logged once per backlog episode; the episode
        ends when the queue drains below half. False once stopped or the decoder is gone."""
        try:
            q.put_nowait(item)
        except queue.Full:
            if not state["backlog"] and getattr(src, "live", False):
                state["backlog"] = True
                _log.warning("audio source %d: transcription backlog full (%d frames); "
                             "capture is waiting on the decoder", idx, QUEUE_FRAMES)
            while True:
                if self._stop.is_set() or gone.is_set():
                    return False
                try:
                    q.put(item, timeout=_POLL_S)
                    break
                except queue.Full:
                    continue
        if state["backlog"] and q.qsize() < QUEUE_FRAMES // 2:
            state["backlog"] = False
        return True

    def _read(self, idx: int, src: AudioSource, q: queue.Queue,
              gone: threading.Event) -> None:
        state = {"backlog": False}
        try:
            while not self._stop.is_set():
                try:
                    for frame in src.frames():
                        if not self._put(idx, src, q, frame, state, gone):
                            return
                    break  # source exhausted or closed
                except Exception as e:
                    if self._stop.is_set():
                        break
                    if not self._put(idx, src, q, _Failed(e), state, gone):
                        return
                    self._stop.wait(self._retry_delay)
        finally:
            self._put(idx, src, q, _END, state, gone)

    # -- decode thread -----------------------------------------------------
    def _decode(self, idx: int, q: queue.Queue, gone: threading.Event) -> None:
        in_outage = False  # notify once per outage, again only after a recovery
        try:
            ch = _Channel(self._engine.new_stream(), self._detector_factory())
            while not self._stop.is_set():
                try:
                    item = q.get(timeout=_POLL_S)
                except queue.Empty:
                    continue
                if item is _END:
                    break
                if self._stop.is_set():
                    break
                if isinstance(item, _Failed):
                    _log.warning("audio source %d failed: %r", idx, item.exc)
                    in_outage = self._outage(ch, in_outage)
                    continue
                frame = item
                try:
                    ch.speaker = frame.speaker
                    end = frame.t + len(frame.pcm) / TARGET_RATE
                    if ch.detector.is_speech(frame.pcm):
                        ch.voice_seen = True
                    self._handle(ch, ch.stream.accept(frame.pcm, frame.t))
                except Exception:  # a bad frame must not end the channel for the call
                    if not in_outage:
                        _log.exception("audio channel %d failed on a frame", idx)
                    in_outage = self._outage(ch, in_outage)
                    continue
                in_outage = False
                self._check_lag(idx, end)  # frame.t is capture time: lag includes the queue
            self._finish(ch)
        except Exception:
            _log.exception("live channel %d crashed", idx)
        finally:
            gone.set()
            with self._lock:
                self._lag.pop(idx, None)

    def _outage(self, ch: _Channel, in_outage: bool) -> bool:
        """Flush the line (never leave a stuck partial or "speaking" flag) and notify
        once per outage. Returns the new in-outage state."""
        self._finish(ch, quiet=in_outage)  # a decoder that keeps failing logs once, not per frame
        if not in_outage:
            self._safe(self._on_notice, DEVICE_NOTICE)
        return True

    def _finish(self, ch: _Channel, quiet: bool = False) -> None:
        try:
            events = ch.stream.flush()
        except Exception:
            if not quiet:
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
