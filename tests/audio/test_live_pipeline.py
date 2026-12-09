import logging
import math
import threading
import time

import numpy as np

from oncall_copilot.audio.capture import AudioFrame, WavFileSource
from oncall_copilot.audio.pipeline import DEVICE_NOTICE, LivePipeline
from oncall_copilot.stt.base import SpeechEvent
from tests.fakes.fake_speech import ScriptedEngine, ScriptedStream, tone_wav

RATE = 16000


class EnergyDetector:
    def is_speech(self, pcm):
        return bool(np.abs(pcm).max() > 0.01)


class NeverVoice:
    def is_speech(self, pcm):
        return False


class Collector:
    def __init__(self):
        self.lock = threading.Lock()
        self.partials, self.segments, self.speaking = [], [], []
        self.notices, self.lags = [], []
        self.partial_seen = threading.Event()

    def on_partial(self, spk, text):
        with self.lock:
            self.partials.append((spk, text))
        if text:
            self.partial_seen.set()

    def on_segment(self, seg):
        with self.lock:
            self.segments.append(seg)

    def on_speaking(self, spk, flag):
        with self.lock:
            self.speaking.append((spk, flag))

    def on_notice(self, msg):
        with self.lock:
            self.notices.append(msg)

    def on_lag(self, s):
        with self.lock:
            self.lags.append(s)


def make(sources, engine, c, detector=EnergyDetector, **kw):
    return LivePipeline(sources, engine, on_partial=c.on_partial, on_segment=c.on_segment,
                        on_speaking=c.on_speaking, on_notice=c.on_notice,
                        detector_factory=detector, retry_delay_s=0.0, **kw)


def run(sources, engine, c, **kw):
    p = make(sources, engine, c, **kw)
    p.start()
    p.wait_until_done(timeout=20)
    p.stop()
    return p


def wav(tmp_path, name, speaker, parts):
    return WavFileSource(tone_wav(tmp_path / name, parts), speaker)


def test_partials_then_one_final_segment_per_line(tmp_path):
    c = Collector()
    src = wav(tmp_path, "c.wav", "client", [(0.3, 1.0), (0, 1.0)])
    run([src], ScriptedEngine({0.3: "our sync client stopped"}), c)
    texts = [t for s, t in c.partials if s == "client"]
    assert texts[-1] == ""
    shown = [t for t in texts if t]
    assert shown[0] == "our" and shown[-1] == "our sync client stopped"
    assert all(b.startswith(a) for a, b in zip(shown, shown[1:]))
    assert len(c.segments) == 1
    seg = c.segments[0]
    assert (seg.speaker, seg.text) == ("client", "our sync client stopped")
    assert seg.start < seg.end
    assert c.speaking == [("client", True), ("client", False)]


def test_channels_run_in_parallel(tmp_path):
    """The client channel only starts once the engineer's line is out: no cross-channel hold."""
    c = Collector()
    engineer_done = threading.Event()
    on_segment = c.on_segment

    def seg_cb(seg):
        on_segment(seg)
        if seg.speaker == "engineer":
            engineer_done.set()

    c.on_segment = seg_cb
    client = Gated(wav(tmp_path, "c.wav", "client", [(0.3, 2.0), (0, 1.0)]), engineer_done)
    eng = wav(tmp_path, "e.wav", "engineer", [(0.5, 0.5), (0, 1.0)])
    run([client, eng], ScriptedEngine({0.3: "client talks for long", 0.5: "engineer short"}), c)
    assert [s.speaker for s in c.segments] == ["engineer", "client"]


def test_junk_final_never_emitted_and_logged(tmp_path, caplog):
    c = Collector()
    src = wav(tmp_path, "c.wav", "client", [(0.3, 1.0), (0, 1.0)])
    with caplog.at_level(logging.INFO):
        run([src], ScriptedEngine({0.3: "um"}), c)
    assert c.segments == []
    assert "dropped junk (filler)" in caplog.text
    assert c.partials[-1] == ("client", "") and c.speaking[-1] == ("client", False)


def test_final_without_voice_is_dropped(tmp_path, caplog):
    c = Collector()
    src = wav(tmp_path, "c.wav", "client", [(0.3, 1.0), (0, 1.0)])
    with caplog.at_level(logging.INFO):
        run([src], ScriptedEngine({0.3: "real words here"}), c, detector=NeverVoice)
    assert c.segments == []
    assert "dropped junk (no_voice)" in caplog.text


class Gated:
    """Holds a source's frames back until `gate` is set."""

    def __init__(self, inner, gate):
        self.inner, self.gate = inner, gate

    def frames(self):
        self.gate.wait(10)
        yield from self.inner.frames()

    def close(self):
        self.inner.close()


class Hanging:
    """Plays the inner source, then blocks (a live source gone quiet) until released."""

    def __init__(self, inner, release):
        self.inner, self.release = inner, release

    def frames(self):
        yield from self.inner.frames()
        self.release.wait(10)

    def close(self):
        self.inner.close()
        self.release.set()


def test_engineer_echo_of_client_partial_dropped(tmp_path, caplog):
    c = Collector()
    said = "does that mean something about permissions"
    release = threading.Event()
    # the client line never finalises: it stays a partial while the engineer finals
    client = Hanging(wav(tmp_path, "c.wav", "client", [(0.3, 2.0)]), release)
    eng = Gated(wav(tmp_path, "e.wav", "engineer", [(0.5, 2.0), (0, 1.0)]), c.partial_seen)
    p = make([client, eng], ScriptedEngine({0.3: said, 0.5: said}), c)
    with caplog.at_level(logging.INFO):
        p.start()
        for _ in range(200):
            if "dropped echo" in caplog.text or any(s.speaker == "engineer" for s in c.segments):
                break
            threading.Event().wait(0.05)
        release.set()
        p.wait_until_done(timeout=20)
        p.stop()
    assert "dropped echo" in caplog.text
    assert [s.speaker for s in c.segments] == ["client"]


class Flaky:
    """Yields the inner frames, then raises OSError once; later calls yield nothing."""

    def __init__(self, inner):
        self.inner, self.calls = inner, 0

    def frames(self):
        self.calls += 1
        if self.calls == 1:
            yield from self.inner.frames()
            raise OSError("device gone")

    def close(self):
        pass


def test_device_error_flushes_partial_and_clears_speaking(tmp_path):
    c = Collector()
    src = Flaky(wav(tmp_path, "c.wav", "engineer", [(0.3, 0.6)]))  # mid-line, no silence
    run([src], ScriptedEngine({0.3: "the sync client crashed"}), c)
    assert c.notices == [DEVICE_NOTICE]
    assert [s.text for s in c.segments] == ["the sync client"]
    assert c.partials[-1] == ("engineer", "")
    assert c.speaking[-1] == ("engineer", False)


class CountingStream:
    def __init__(self):
        self.n = 0

    def accept(self, pcm, t):
        self.n += 1
        return [SpeechEvent("partial", f"w{self.n}", 0.0, t)]

    def flush(self):
        return [SpeechEvent("final", f"w{self.n} done", 0.0, 1.0)]


class CountingEngine:
    def new_stream(self):
        return CountingStream()


class ListSource:
    def __init__(self, frames, on_frame=None):
        self.list, self.on_frame = frames, on_frame

    def frames(self):
        for f in self.list:
            if self.on_frame:
                self.on_frame(f)
            yield f

    def close(self):
        pass


def frames_of(n, amp=0.3, dur=0.03):
    pcm = np.full(int(RATE * dur), amp, dtype=np.float32)
    return [AudioFrame("client", pcm, i * dur) for i in range(n)]


def test_partials_throttled_to_5_per_second():
    c = Collector()
    ticks = iter(i * 0.05 for i in range(10_000))  # 20 partials span 1 s
    run([ListSource(frames_of(20))], CountingEngine(), c, clock=lambda: next(ticks))
    shown = [t for _, t in c.partials if t]
    assert len(shown) <= 6
    assert shown[-1] == "w20"


class HookStream(CountingStream):
    """A CountingStream that calls `hook(pcm, t)` before each decode."""

    def __init__(self, hook):
        super().__init__()
        self.hook = hook

    def accept(self, pcm, t):
        self.hook(pcm, t)
        return super().accept(pcm, t)


class HookEngine:
    def __init__(self, hook):
        self.hook = hook

    def new_stream(self):
        return HookStream(self.hook)


def test_lag_reported_when_over_threshold():
    c = Collector()
    state = {"now": 0.0}

    def advance(pcm, t):  # the wall clock as the decoder reaches each frame
        state["now"] = t + len(pcm) / RATE + (3.0 if t < 1.0 else 0.0)

    run([ListSource(frames_of(100))], HookEngine(advance), c,
        lag_now=lambda: state["now"], on_lag=c.on_lag)
    assert 3.0 in c.lags
    assert c.lags[-1] == 0.0


def test_lag_reported_when_decode_falls_behind_capture():
    """frame.t is capture time: frames queued while the decoder is stuck show up as lag."""
    c = Collector()
    captured = {"end": 0.0}
    all_read = threading.Event()

    def on_frame(f):
        captured["end"] = f.t + len(f.pcm) / RATE

    class Src(ListSource):
        def frames(self):
            yield from super().frames()
            all_read.set()

    def stall_first(pcm, t):
        if t == 0.0:
            all_read.wait(3)  # the decoder is busy while 3 s of audio is captured

    run([Src(frames_of(100), on_frame)], HookEngine(stall_first), c,
        lag_now=lambda: captured["end"], on_lag=c.on_lag)
    assert c.lags and max(c.lags) >= 2.9
    assert c.lags[-1] == 0.0


class RealTimeSource:
    """A sound card: frame i exists from start + i*dur and is overwritten 60 ms later,
    so a frame not read within 60 ms of its production is lost."""

    live = True
    KEEP_S = 0.06

    def __init__(self, n, dur=0.02, amp=0.3):
        self.n, self.dur = n, dur
        self.pcm = np.full(int(RATE * dur), amp, dtype=np.float32)
        self.lost = 0
        self._closed = False

    def frames(self):
        start = time.monotonic()
        i = 0
        while i < self.n and not self._closed:
            now = time.monotonic()
            ready = start + i * self.dur
            if now < ready:
                time.sleep(ready - now)
                now = time.monotonic()
            first = max(i, math.ceil((now - self.KEEP_S - start) / self.dur))
            first = min(first, self.n)
            self.lost += first - i
            i = first
            if i >= self.n:
                break
            yield AudioFrame("client", self.pcm, i * self.dur)
            i += 1

    def close(self):
        self._closed = True


class SlowStream(ScriptedStream):
    """Decoding stalls ~200 ms every `every` frames, like the real model's chunk step."""

    def __init__(self, lines, every, pause):
        super().__init__(lines)
        self.every, self.pause, self.accepted = every, pause, 0

    def accept(self, pcm, t):
        self.accepted += 1
        if self.accepted % self.every == 0:
            time.sleep(self.pause)
        return super().accept(pcm, t)


class SlowEngine:
    def __init__(self, lines, every=15, pause=0.2):
        self.lines, self.every, self.pause = lines, every, pause
        self.streams = []

    def new_stream(self):
        st = SlowStream(self.lines, self.every, self.pause)
        self.streams.append(st)
        return st


def test_slow_decode_loses_no_live_audio():
    c = Collector()
    src = RealTimeSource(50)
    engine = SlowEngine({0.3: "our sync client stopped"})
    run([src], engine, c)
    assert src.lost == 0
    assert engine.streams[0].accepted == 50
    assert [s.text for s in c.segments] == ["our sync client stopped"]


class Outage:
    """Fails `fails` times in a row (one outage), then plays the inner source."""

    def __init__(self, inner, fails):
        self.inner, self.fails, self.calls = inner, fails, 0

    def frames(self):
        self.calls += 1
        if self.calls <= self.fails:
            raise OSError("device gone")
        yield from self.inner.frames()

    def close(self):
        pass


def test_reader_device_error_one_notice_then_recovery(tmp_path):
    c = Collector()
    src = Outage(wav(tmp_path, "c.wav", "client", [(0.3, 1.5), (0, 1.0)]), fails=2)
    run([src], ScriptedEngine({0.3: "the sync client crashed"}), c)
    assert c.notices == [DEVICE_NOTICE]
    assert src.calls == 3
    assert [s.text for s in c.segments] == ["the sync client crashed"]
    assert c.speaking[-1] == ("client", False)


class Endless:
    """A live source that never ends and ignores close(): only stop() can end its reader."""

    live = True

    def frames(self):
        pcm = np.full(480, 0.3, dtype=np.float32)
        i = 0
        while True:
            yield AudioFrame("client", pcm, i * 0.03)
            i += 1

    def close(self):
        pass


def test_stop_returns_promptly_with_a_full_queue(caplog):
    c = Collector()
    p = make([Endless()], SlowEngine({0.3: "words"}, every=1, pause=0.01), c)
    with caplog.at_level(logging.WARNING):
        p.start()
        deadline = time.monotonic() + 5
        while "backlog" not in caplog.text and time.monotonic() < deadline:
            time.sleep(0.02)
        assert "backlog" in caplog.text  # the live source is being held back, not dropped
        t0 = time.monotonic()
        p.stop()
        elapsed = time.monotonic() - t0
    assert elapsed < 1.0
    assert sum("backlog" in r.getMessage() for r in caplog.records) == 1  # once per episode


class CrashingEngine:
    def new_stream(self):
        raise RuntimeError("model failed")


def test_decoder_crash_does_not_hang_wait_until_done():
    c = Collector()
    p = make([ListSource(frames_of(3000))], CrashingEngine(), c)  # more frames than the queue
    p.start()
    t0 = time.monotonic()
    p.wait_until_done(timeout=5)
    assert time.monotonic() - t0 < 2.0
    p.stop()


class HiccupStream(ScriptedStream):
    """Raises once on the given frame, then decodes normally."""

    def __init__(self, lines, bad_frame):
        super().__init__(lines)
        self.bad_frame, self.n = bad_frame, 0

    def accept(self, pcm, t):
        self.n += 1
        if self.n == self.bad_frame:
            raise RuntimeError("decoder hiccup")
        return super().accept(pcm, t)


class HiccupEngine:
    def __init__(self, lines, bad_frame):
        self.lines, self.bad_frame = lines, bad_frame

    def new_stream(self):
        return HiccupStream(self.lines, self.bad_frame)


def test_decode_error_on_one_frame_keeps_the_channel_alive(tmp_path):
    """As before the reader split: a per-frame error flushes the line and capture goes on."""
    c = Collector()
    src = wav(tmp_path, "c.wav", "client", [(0.3, 0.6), (0, 1.0), (0.4, 1.5), (0, 1.0)])
    run([src], HiccupEngine({0.3: "first line here", 0.4: "second line after"}, 10), c)
    assert c.notices == [DEVICE_NOTICE]
    assert [s.text for s in c.segments][-1] == "second line after"


class BrokenStream(ScriptedStream):
    """accept() and flush() always raise: a decoder that never recovers."""

    def accept(self, pcm, t):
        raise RuntimeError("broken decoder")

    def flush(self):
        raise RuntimeError("broken flush")


class BrokenEngine:
    def new_stream(self):
        return BrokenStream({})


def test_broken_decoder_logs_once_per_outage_not_every_frame(tmp_path, caplog):
    c = Collector()
    src = wav(tmp_path, "c.wav", "client", [(0.3, 2.0)])  # ~66 frames, all failing
    with caplog.at_level(logging.WARNING):
        run([src], BrokenEngine(), c)
    tracebacks = [r for r in caplog.records if r.exc_info]
    assert len(tracebacks) <= 3, [r.getMessage() for r in tracebacks]
    assert c.notices == [DEVICE_NOTICE]
