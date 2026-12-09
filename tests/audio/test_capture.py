import wave
from pathlib import Path

import numpy as np
import pytest

from oncall_copilot.audio.capture import (
    WasapiCapture,
    WavFileSource,
    to_16k_mono,
)


def test_to_16k_mono_downmix_and_resample():
    t = np.arange(48000) / 48000
    mono = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    stereo = np.stack([mono, mono * 0.5], axis=1)
    out = to_16k_mono(stereo, 48000, 2)
    assert out.dtype == np.float32
    assert out.shape == (16000,)
    assert np.all(np.abs(out) <= 1.0)
    # flat interleaved input works too
    out2 = to_16k_mono(stereo.reshape(-1), 48000, 2)
    assert out2.shape == (16000,)


def _write_wav(path: Path, seconds: float = 1.0, rate: int = 16000) -> None:
    n = int(rate * seconds)
    pcm = (0.3 * np.sin(2 * np.pi * 220 * np.arange(n) / rate) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def test_wav_source_frames(tmp_path):
    p = tmp_path / "a.wav"
    _write_wav(p)
    src = WavFileSource(p, "client")
    frames = list(src.frames())
    assert 32 <= len(frames) <= 34
    assert all(f.speaker == "client" for f in frames)
    assert all(f.pcm.dtype == np.float32 for f in frames)
    assert all(len(f.pcm) == 480 for f in frames[:-1])
    ts = [f.t for f in frames]
    assert ts == sorted(ts) and len(set(ts)) == len(ts)
    src.close()


class FakeStream:
    def __init__(self, script):
        self.script = list(script)
        self.closed = False

    def read(self, n, exception_on_overflow=False):
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return np.full(n * 2, 0.1, dtype=np.float32).tobytes()

    def stop_stream(self):
        pass

    def close(self):
        self.closed = True


def test_wasapi_recovers_from_read_oserror():
    s1 = FakeStream([None, OSError("device gone")])
    s2 = FakeStream([None, None])
    streams = [s1, s2]
    opens = []

    def opener():
        opens.append(1)
        return streams[len(opens) - 1], 48000, 2

    changes, sleeps = [], []
    cap = WasapiCapture(
        "engineer", "mic", None,
        on_device_change=lambda: changes.append(1),
        opener=opener, sleep=sleeps.append,
    )
    it = cap.frames()
    got = [next(it) for _ in range(3)]
    assert all(f.speaker == "engineer" for f in got)
    assert all(len(f.pcm) == 480 for f in got)
    assert changes == [1]
    assert sleeps == [1.0]
    assert len(opens) == 2
    assert s1.closed
    cap.close()
    assert list(it) == []  # no raise after close


def test_wasapi_retries_when_reopen_fails():
    calls = []

    def opener():
        calls.append(1)
        if len(calls) == 1:
            raise OSError("no device")
        return FakeStream([None]), 48000, 2

    sleeps = []
    cap = WasapiCapture("client", "loopback", None, opener=opener, sleep=sleeps.append)
    f = next(cap.frames())
    assert f.speaker == "client"
    assert len(calls) == 2 and sleeps == [1.0]
    cap.close()


class StarvedStream:
    """Reports no data available, like loopback during silence."""

    def __init__(self):
        self.reads = 0

    def get_read_available(self):
        return 0

    def read(self, n, exception_on_overflow=False):
        self.reads += 1
        raise AssertionError("must not block-read when nothing is available")

    def stop_stream(self):
        pass

    def close(self):
        pass


def test_loopback_zero_fills_with_wall_clock_t_and_close_responsive():
    now = [100.0]
    stream = StarvedStream()
    cap = WasapiCapture("client", "loopback", None, frame_ms=1,
                        opener=lambda: (stream, 48000, 2),
                        clock=lambda: now[0])
    it = cap.frames()
    a = next(it)
    now[0] += 0.5
    b = next(it)
    assert not a.pcm.any() and len(a.pcm) == 16
    assert b.t - a.t == pytest.approx(0.5)
    assert stream.reads == 0
    cap.close()
    assert list(it) == []


def test_mic_is_never_zero_filled():
    class MicStream(StarvedStream):
        def read(self, n, exception_on_overflow=False):
            return np.full(n * 2, 0.2, dtype=np.float32).tobytes()

    cap = WasapiCapture("engineer", "mic", None, opener=lambda: (MicStream(), 48000, 2))
    f = next(cap.frames())
    assert f.pcm.any()
    cap.close()


def test_frames_survives_non_oserror_and_raising_callback():
    calls = []

    def opener():
        calls.append(1)
        if len(calls) == 1:
            raise KeyError("defaultInputDevice")
        return (FakeStream([RuntimeError("boom"), None]) if len(calls) == 2
                else FakeStream([None])), 48000, 2

    def bad_cb():
        raise ValueError("cb")

    cap = WasapiCapture("engineer", "mic", None, on_device_change=bad_cb,
                        opener=opener, sleep=lambda s: None)
    f = next(cap.frames())
    assert f.speaker == "engineer" and len(calls) == 3
    cap.close()


def test_live_flag_marks_sources_that_lose_audio_when_not_read(tmp_path):
    """The pipeline warns about a full backlog only for sources that can't be paused."""
    path = tmp_path / "s.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * 160)
    assert WavFileSource(path, "client").live is False
    assert WavFileSource(path, "client", realtime=True).live is True
    assert WasapiCapture("engineer", "mic", None, opener=lambda: (None, 16000, 1)).live is True
