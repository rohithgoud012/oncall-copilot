"""Ordering, stall release and outage handling for TranscriptPipeline."""
import threading
import time

from oncall_copilot.audio.capture import WavFileSource
from oncall_copilot.audio.pipeline import TranscriptPipeline
from tests.audio.test_pipeline import Collector, EnergyDetector, FakeTranscriber, write_wav


class GatedSource:
    """Yields wav frames, blocking at frame `pause_at` until the gate opens."""

    def __init__(self, inner, pause_at=None):
        self.inner = inner
        self.pause_at = pause_at
        self.gate = threading.Event()
        if pause_at is None:
            self.gate.set()

    def frames(self):
        for i, f in enumerate(self.inner.frames()):
            if i == self.pause_at:
                self.gate.wait(10)
            yield f

    def close(self):
        self.gate.set()
        self.inner.close()


def test_pipeline_reorders_by_end_time(tmp_path):
    # The client utterance ends at 1.0 s but its source stalls at 1.2 s, before the
    # utterance is cut. The engineer utterance (ends ~2.8 s) is queued first and
    # must be held until the client source has advanced past it, so the client
    # segment is emitted first even though it was enqueued second.
    client = write_wav(tmp_path / "c.wav", [(1.0, 0.3), (3.5, 0.0)])
    eng = write_wav(tmp_path / "e.wav", [(1.8, 0.0), (1.0, 0.6), (1.0, 0.0)])
    csrc = GatedSource(WavFileSource(client, "client"), pause_at=40)
    c = Collector()
    tr = FakeTranscriber({0.3: "client first", 0.6: "engineer second"})
    p = TranscriptPipeline([csrc, WavFileSource(eng, "engineer")], EnergyDetector, tr, "",
                           c.on_segment, c.on_speaking, c.on_notice)
    p.start()
    time.sleep(0.7)
    assert c.segments == []  # engineer utterance is held, not emitted out of order
    csrc.gate.set()
    p.wait_until_done(timeout=20)
    p.stop()
    assert [s.speaker for s in c.segments] == ["client", "engineer"]


def test_stalled_source_released_after_max_hold(tmp_path):
    eng = write_wav(tmp_path / "e.wav", [(0.5, 0.6), (1.0, 0.0)])
    client = write_wav(tmp_path / "c.wav", [(3.0, 0.0)])
    csrc = GatedSource(WavFileSource(client, "client"), pause_at=1)  # never advances
    c = Collector()
    p = TranscriptPipeline([csrc, WavFileSource(eng, "engineer")], EnergyDetector,
                           FakeTranscriber({0.6: "hold me"}), "", c.on_segment,
                           c.on_speaking, c.on_notice, max_hold_s=0.3)
    p.start()
    time.sleep(0.1)
    assert c.segments == []  # still within the hold window
    deadline = time.monotonic() + 5
    while not c.segments and time.monotonic() < deadline:
        time.sleep(0.05)
    assert [s.text for s in c.segments] == ["hold me"]
    p.stop()


class DropMidSpeech:
    """Raises mid-utterance on the first `failures` calls, then plays normally."""

    def __init__(self, inner, failures):
        self.inner, self.failures, self.calls = inner, failures, 0

    def frames(self):
        self.calls += 1
        if self.calls <= self.failures:
            for i, f in enumerate(self.inner.frames()):
                yield f
                if i == 10:
                    raise OSError("unplugged")
        else:
            yield from self.inner.frames()

    def close(self):
        self.inner.close()


def test_error_mid_speech_clears_speaking_flag_and_notifies_per_outage(tmp_path):
    wav = write_wav(tmp_path / "e.wav", [(1.0, 0.6), (1.0, 0.0)])
    src = DropMidSpeech(WavFileSource(wav, "engineer"), failures=2)
    c = Collector()
    p = TranscriptPipeline([src], EnergyDetector, FakeTranscriber({0.6: "ok"}), "",
                           c.on_segment, c.on_speaking, c.on_notice, retry_delay_s=0.01)
    p.start()
    p.wait_until_done(timeout=20)
    p.stop()
    flags = [f for _, f in c.speaking]
    assert flags[-1] is False
    assert all(a != b for a, b in zip(flags, flags[1:]))  # never a stuck/duplicated flag
    assert flags[:4] == [True, False, True, False]  # reset on first failure, on second too
    assert len(c.notices) == 2  # frames flowed between failures, so two separate outages


def test_repeated_failure_without_recovery_notifies_once(tmp_path):
    class AlwaysFail:
        def __init__(self):
            self.calls = 0

        def frames(self):
            self.calls += 1
            if self.calls > 5:
                return
            raise OSError("gone")
            yield  # pragma: no cover

        def close(self):
            pass

    src = AlwaysFail()
    c = Collector()
    p = TranscriptPipeline([src], EnergyDetector, FakeTranscriber({}), "",
                           c.on_segment, c.on_speaking, c.on_notice, retry_delay_s=0.01)
    p.start()
    p.wait_until_done(timeout=20)
    p.stop()
    assert src.calls == 6
    assert c.notices == ["Audio device changed"]
