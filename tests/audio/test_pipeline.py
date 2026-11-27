import threading
import wave
from pathlib import Path

import numpy as np

from oncall_copilot.audio.capture import AudioFrame, WavFileSource
from oncall_copilot.audio.pipeline import TranscriptPipeline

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


class FakeTranscriber:
    """Text keyed on amplitude so results do not depend on thread timing."""

    def __init__(self, texts):
        self.texts = texts
        self.hints = []

    def transcribe(self, audio, prompt_hint=""):
        self.hints.append(prompt_hint)
        return self.texts[round(float(np.abs(audio).max()), 1)]


class Collector:
    def __init__(self):
        self.segments, self.speaking, self.notices = [], [], []
        self.lock = threading.Lock()

    def on_segment(self, seg):
        with self.lock:
            self.segments.append(seg)

    def on_speaking(self, speaker, flag):
        with self.lock:
            self.speaking.append((speaker, flag))

    def on_notice(self, msg):
        with self.lock:
            self.notices.append(msg)


def run_pipeline(sources, texts, vocab="Acme"):
    c = Collector()
    tr = FakeTranscriber(texts)
    p = TranscriptPipeline(sources, EnergyDetector, tr, vocab, c.on_segment,
                           c.on_speaking, c.on_notice)
    p.start()
    p.wait_until_done(timeout=20)
    p.stop()
    return c, tr


def two_sources(tmp_path):
    # client talks 0.0-1.0 s; engineer answers 1.8-2.8 s
    client = write_wav(tmp_path / "c.wav", [(1.0, 0.3), (2.5, 0.0)])
    eng = write_wav(tmp_path / "e.wav", [(1.8, 0.0), (1.0, 0.6), (0.7, 0.0)])
    return [WavFileSource(client, "client"), WavFileSource(eng, "engineer")]


def test_pipeline_labels_and_orders(tmp_path):
    c, tr = run_pipeline(two_sources(tmp_path), {0.3: "sync is failing", 0.6: "checking now"})
    assert [(s.speaker, s.text) for s in c.segments] == [
        ("client", "sync is failing"), ("engineer", "checking now")]
    starts = [s.start for s in c.segments]
    assert starts == sorted(starts)
    assert abs(c.segments[0].start - 0.0) < 0.1
    assert abs(c.segments[1].start - 1.8) < 0.1
    assert set(tr.hints) == {"Acme"}


def test_pipeline_drops_echo(tmp_path):
    client = write_wav(tmp_path / "c.wav", [(1.0, 0.3), (2.0, 0.0)])
    mic = write_wav(tmp_path / "e.wav", [(0.2, 0.0), (1.0, 0.6), (1.8, 0.0)])
    srcs = [WavFileSource(client, "client"), WavFileSource(mic, "engineer")]
    c, _ = run_pipeline(srcs, {0.3: "Can you restart the service", 0.6: "can you restart the service?"})
    assert [s.speaker for s in c.segments] == ["client"]


def test_on_speaking_events(tmp_path):
    c, _ = run_pipeline(two_sources(tmp_path), {0.3: "a", 0.6: "b"})
    eng = [flag for spk, flag in c.speaking if spk == "engineer"]
    assert eng == [True, False]
    cl = [flag for spk, flag in c.speaking if spk == "client"]
    assert cl == [True, False]


class FlakySource:
    """First frames() call raises OSError; the second yields real frames."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def frames(self):
        self.calls += 1
        if self.calls == 1:
            raise OSError("device gone")
        yield from self.inner.frames()

    def close(self):
        self.inner.close()


def test_source_error_emits_notice_and_continues(tmp_path):
    client = write_wav(tmp_path / "c.wav", [(1.0, 0.3), (1.0, 0.0)])
    src = FlakySource(WavFileSource(client, "client"))
    c = Collector()
    p = TranscriptPipeline([src], EnergyDetector, FakeTranscriber({0.3: "hello there"}),
                           "", c.on_segment, c.on_speaking, c.on_notice,
                           retry_delay_s=0.01)
    p.start()
    p.wait_until_done(timeout=20)
    p.stop()
    assert c.notices == ["Audio device changed"]
    assert [s.text for s in c.segments] == ["hello there"]


def test_transcriber_error_does_not_kill_worker(tmp_path):
    class Flaky:
        n = 0

        def transcribe(self, audio, prompt_hint=""):
            Flaky.n += 1
            if Flaky.n == 1:
                raise RuntimeError("decode failed")
            return "second one"

    wav = write_wav(tmp_path / "c.wav", [(0.5, 0.3), (1.0, 0.0), (0.5, 0.3), (1.0, 0.0)])
    c = Collector()
    p = TranscriptPipeline([WavFileSource(wav, "client")], EnergyDetector, Flaky(), "",
                           c.on_segment, c.on_speaking, c.on_notice)
    p.start()
    p.wait_until_done(timeout=20)
    p.stop()
    assert [s.text for s in c.segments] == ["second one"]


def test_pipeline_drops_echo_that_ends_before_client(tmp_path):
    # The client speaks 0-2.0 s; the attenuated echo on the mic ends earlier (0.2-1.5 s), so
    # the mic utterance is cut before the client one exists. It must still be checked
    # against the client text (review finding F1).
    for realtime in (False, True):
        client = write_wav(tmp_path / f"c{realtime}.wav", [(2.0, 0.3), (2.0, 0.0)])
        mic = write_wav(tmp_path / f"e{realtime}.wav", [(0.2, 0.0), (1.3, 0.6), (2.5, 0.0)])
        srcs = [WavFileSource(client, "client", realtime=realtime),
                WavFileSource(mic, "engineer", realtime=realtime)]
        c, _ = run_pipeline(srcs, {0.3: "Can you restart the service",
                                   0.6: "can you restart the service?"})
        assert [s.speaker for s in c.segments] == ["client"], realtime


def test_pipeline_keeps_real_engineer_reply_during_client_speech(tmp_path):
    # Not an echo: different words. It is held until the client turn is transcribed, then
    # emitted in end-time order.
    client = write_wav(tmp_path / "c.wav", [(2.0, 0.3), (2.0, 0.0)])
    mic = write_wav(tmp_path / "e.wav", [(0.2, 0.0), (1.3, 0.6), (2.5, 0.0)])
    srcs = [WavFileSource(client, "client"), WavFileSource(mic, "engineer")]
    c, tr = run_pipeline(srcs, {0.3: "the sync stopped on monday", 0.6: "let me check the logs"})
    assert [(s.speaker, s.text) for s in c.segments] == [
        ("engineer", "let me check the logs"), ("client", "the sync stopped on monday")]
    assert len(tr.hints) == 2  # each utterance transcribed exactly once


def test_queue_depth_logged_when_transcription_falls_behind(tmp_path, caplog):
    wav = write_wav(tmp_path / "c.wav", [(11.0, 0.3), (1.0, 0.0)])
    with caplog.at_level("WARNING", logger="oncall_copilot.audio.pipeline"):
        run_pipeline([WavFileSource(wav, "client")], {0.3: "long monologue"})
    assert any("s of audio waiting" in r.getMessage() for r in caplog.records)


def test_queue_depth_not_logged_for_short_backlog(tmp_path, caplog):
    wav = write_wav(tmp_path / "c.wav", [(2.0, 0.3), (1.0, 0.0)])
    with caplog.at_level("WARNING", logger="oncall_copilot.audio.pipeline"):
        run_pipeline([WavFileSource(wav, "client")], {0.3: "short"})
    assert not any("audio waiting" in r.getMessage() for r in caplog.records)
