"""Audio sources: WASAPI loopback/mic capture and WAV playback.

All sources yield speaker-labelled float32 mono 16 kHz frames.
"""
from __future__ import annotations

import logging
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Literal, Protocol

import numpy as np
import soxr

from oncall_copilot.session.models import Speaker

TARGET_RATE = 16000
REOPEN_DELAY_S = 1.0
_log = logging.getLogger(__name__)
_T0 = time.monotonic()  # shared time base for every live capture source
_PA_LOCK = threading.Lock()  # PortAudio init/terminate is not thread-safe


@dataclass(frozen=True)
class AudioFrame:
    speaker: Speaker
    pcm: np.ndarray  # float32 mono 16 kHz
    t: float  # seconds since the source started


class AudioSource(Protocol):
    """A source may set `live = True` when frames are lost unless read on time (a sound
    card); the pipeline then warns if it ever has to hold the source back."""

    def frames(self) -> Iterator[AudioFrame]: ...

    def close(self) -> None: ...


def to_16k_mono(data: np.ndarray, rate: int, channels: int) -> np.ndarray:
    """Downmix interleaved/(n, channels) audio to mono and resample to 16 kHz."""
    arr = np.asarray(data, dtype=np.float32).reshape(-1, channels)
    mono = arr.mean(axis=1) if channels > 1 else arr[:, 0]
    if rate != TARGET_RATE:
        mono = soxr.resample(mono, rate, TARGET_RATE)
    return np.ascontiguousarray(mono, dtype=np.float32)


class WavFileSource:
    """Plays a WAV file as frames; realtime=True paces output at wall-clock speed."""

    def __init__(self, path: Path, speaker: Speaker, realtime: bool = False,
                 frame_ms: int = 30):
        self.path = Path(path)
        self.speaker = speaker
        self.realtime = realtime
        self.frame_ms = frame_ms
        self._closed = False

    @property
    def live(self) -> bool:
        return self.realtime

    def frames(self) -> Iterator[AudioFrame]:
        with wave.open(str(self.path), "rb") as w:
            rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            if width != 2:
                raise ValueError("only 16-bit PCM WAV files are supported")
            raw = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        audio = to_16k_mono(raw.astype(np.float32) / 32768.0, rate, ch)
        size = TARGET_RATE * self.frame_ms // 1000
        start = time.monotonic()
        for i in range(0, len(audio), size):
            if self._closed:
                return
            t = i / TARGET_RATE
            if self.realtime:
                delay = start + t - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            yield AudioFrame(self.speaker, audio[i:i + size], t)

    def close(self) -> None:
        self._closed = True


class WasapiCapture:
    """Captures the default speaker output (loopback) or microphone via WASAPI.

    `opener` returns (stream, native_rate, native_channels); it is injectable so
    recovery logic can be tested without hardware.
    """

    live = True  # the device buffer holds ~60 ms: frames not read in time are lost

    def __init__(self, speaker: Speaker, kind: Literal["loopback", "mic"],
                 device_name: str | None, frame_ms: int = 30,
                 on_device_change: Callable[[], None] | None = None,
                 opener: Callable[[], tuple[object, int, int]] | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.speaker = speaker
        self.kind = kind
        self.device_name = device_name
        self.frame_ms = frame_ms
        self.on_device_change = on_device_change
        self._opener = opener or self._open_default
        self._sleep = sleep
        self._clock = clock
        self._closed = False
        self._stream = None
        self._rate = TARGET_RATE
        self._channels = 1
        self._pa = None
        self._running = False

    # -- device handling ------------------------------------------------
    def _open_default(self) -> tuple[object, int, int]:
        with _PA_LOCK:
            return self._open_default_locked()

    def _open_default_locked(self) -> tuple[object, int, int]:
        import pyaudiowpatch as pyaudio

        if self._pa is not None:
            self._pa.terminate()  # drop stale device list so defaults re-resolve
        self._pa = pa = pyaudio.PyAudio()
        dev = self._pick_device(pa, pyaudio)
        rate = int(dev["defaultSampleRate"])
        ch = max(1, int(dev["maxInputChannels"]))
        stream = pa.open(format=pyaudio.paFloat32, channels=ch, rate=rate,
                         input=True, input_device_index=dev["index"],
                         frames_per_buffer=rate * self.frame_ms // 1000)
        return stream, rate, ch

    def _pick_device(self, pa, pyaudio) -> dict:
        if self.device_name:
            needle = self.device_name.lower()
            for i in range(pa.get_device_count()):
                d = pa.get_device_info_by_index(i)
                if d["maxInputChannels"] < 1 or needle not in d["name"].lower():
                    continue
                if bool(d.get("isLoopbackDevice")) == (self.kind == "loopback"):
                    return d
            raise OSError(f"audio device matching {self.device_name!r} not found")
        if self.kind == "loopback":
            return pa.get_default_wasapi_loopback()
        api = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        return pa.get_device_info_by_index(api["defaultInputDevice"])

    def _drop_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop_stream()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _ensure_stream(self) -> bool:
        """Open the stream if needed, retrying every second. False if closed."""
        while self._stream is None and not self._closed:
            try:
                self._stream, self._rate, self._channels = self._opener()
            except Exception as e:  # never let a bad device lookup escape frames()
                _log.warning("audio open failed (%s): %r", self.kind, e)
                self._sleep(REOPEN_DELAY_S)
        return not self._closed

    def _data_ready(self, n: int) -> bool:
        """Wait up to one frame period for n frames; True if available.

        Only loopback can starve (no data while output is silent); the mic read
        blocks normally, so it is never zero-filled."""
        if self.kind != "loopback":
            return True
        avail = getattr(self._stream, "get_read_available", None)
        if avail is None:  # test fakes / streams that always block-read
            return True
        deadline = time.monotonic() + self.frame_ms / 1000
        while avail() < n:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.005)
        return True

    def read_chunk(self) -> np.ndarray | None:
        """Read one chunk at native format. On OSError, notify, wait 1 s, reopen
        the current default device and return None."""
        if not self._ensure_stream():
            return None
        n = self._rate * self.frame_ms // 1000
        try:
            if not self._data_ready(n):
                # WASAPI loopback delivers nothing while the output is silent;
                # emit silence so the stream keeps its clock and close() works.
                return np.zeros(n * self._channels, dtype=np.float32)
            raw = self._stream.read(n, exception_on_overflow=False)
        except Exception as e:  # OSError = device gone; anything else is retried too
            if self._closed:
                return None
            _log.warning("audio read failed (%s): %r", self.kind, e)
            self._drop_stream()
            if self.on_device_change:
                try:
                    self.on_device_change()
                except Exception:
                    _log.exception("on_device_change callback failed")
            self._sleep(REOPEN_DELAY_S)
            self._ensure_stream()
            return None
        return np.frombuffer(raw, dtype=np.float32)

    def frames(self) -> Iterator[AudioFrame]:
        self._running = True
        try:
            while not self._closed:
                chunk = self.read_chunk()
                if chunk is None:
                    continue
                pcm = to_16k_mono(chunk, self._rate, self._channels)
                yield AudioFrame(self.speaker, pcm, self._clock() - _T0)
        finally:
            self._running = False
            self._release()

    def _release(self) -> None:
        self._drop_stream()
        with _PA_LOCK:
            if self._pa is not None:
                try:
                    self._pa.terminate()
                except Exception:
                    pass
                self._pa = None

    def close(self) -> None:
        """Stop capture. While frames() is running it releases the device itself
        (in its own thread) so PortAudio is never torn down mid-read."""
        self._closed = True
        if not self._running:
            self._release()
