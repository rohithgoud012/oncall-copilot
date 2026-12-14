"""Streaming speech engine on ElevenLabs Scribe Realtime (one websocket per audio source).

Audio goes up as 16 kHz PCM; Scribe's own VAD commits each line after ``endpoint_silence_s``
of quiet, so ``partial_transcript`` becomes a partial and ``committed_transcript`` a final.
A line that runs longer than ``max_line_s`` is committed by hand. Keyterms are passed as
query parameters on connect.
"""
from __future__ import annotations

import base64
import logging
import os
import queue
import time
from urllib.parse import urlencode

import numpy as np

from oncall_copilot.stt.base import SpeechEvent
from oncall_copilot.stt.ws_link import WsLink

_log = logging.getLogger(__name__)
SAMPLE_RATE = 16000
BASE_URL = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
FLUSH_WAIT_S = 2.5   # how long flush() waits for the commit to come back
RETRY_GAP_S = 2.0    # after a failed connect, do not hammer the server


def api_key_from_env() -> str:
    """The environment variable wins; else the gitignored local_secrets.py (prototype)."""
    key = os.environ.get("ELEVENLABS_API_KEY", "")
    if key:
        return key
    try:
        from oncall_copilot import local_secrets
    except ImportError:
        return ""
    return getattr(local_secrets, "ELEVENLABS_API_KEY", "").strip()


def _pcm16_b64(x: np.ndarray) -> str:
    return base64.b64encode((np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()).decode("ascii")


class ScribeEngine:
    def __init__(self, api_key: str, *, model: str = "scribe_v2_realtime",
                 endpoint_silence_s: float = 1.0, max_line_s: float = 20.0,
                 keywords: list[str] | None = None, language: str = "en",
                 base_url: str = BASE_URL) -> None:
        if not api_key:
            raise RuntimeError("no ElevenLabs key: set ELEVENLABS_API_KEY or fill in src/oncall_copilot/local_secrets.py")
        self._key = api_key
        self.endpoint_silence_s, self.max_line_s = endpoint_silence_s, max_line_s
        params: list[tuple[str, str]] = [
            ("model_id", model), ("audio_format", "pcm_16000"), ("commit_strategy", "vad"),
            ("vad_silence_threshold_secs", f"{endpoint_silence_s:g}")]
        if language:
            params.append(("language_code", language))
        params += [("keyterms", k.strip()) for k in (keywords or []) if k.strip()]
        self.url = f"{base_url}?{urlencode(params)}"
        _log.info("speech engine ready: elevenlabs %s", model)

    def connect(self) -> WsLink:
        link = WsLink(self.url, {"xi-api-key": self._key})
        link.start()
        return link

    def new_stream(self) -> ScribeStream:
        return ScribeStream(self)


class ScribeStream:
    def __init__(self, engine: ScribeEngine) -> None:
        self._e = engine
        self._link: WsLink | None = None
        self._retry_at = 0.0
        self._seg_start: float | None = None  # source time of the line's first words
        self._last_end = 0.0
        self._cap_sent = False

    # -- public ------------------------------------------------------------------
    def accept(self, pcm: np.ndarray, t: float) -> list[SpeechEvent]:
        self._last_end = t + len(pcm) / SAMPLE_RATE
        link = self._ensure_link()
        link.send({"message_type": "input_audio_chunk", "sample_rate": SAMPLE_RATE,
                   "audio_base_64": _pcm16_b64(np.ascontiguousarray(pcm, dtype=np.float32))})
        events = self._drain(t)
        if (self._seg_start is not None and not self._cap_sent
                and self._last_end - self._seg_start >= self._e.max_line_s):
            self._commit()
            self._cap_sent = True
        return events

    def flush(self) -> list[SpeechEvent]:
        """Commit the line in progress and wait briefly for its final. The stream stays usable."""
        if self._link is None or not self._link.alive:
            return []
        events = self._drain(self._last_end)
        if self._seg_start is None:
            return events
        self._commit()
        deadline = time.monotonic() + FLUSH_WAIT_S
        while time.monotonic() < deadline and self._link.alive:
            more = self._drain(self._last_end)
            events += more
            if any(e.kind == "final" for e in more):
                break
            time.sleep(0.03)
        return events

    def close(self) -> None:
        if self._link is not None:
            self._link.close()
            self._link = None

    # -- internals ---------------------------------------------------------------
    def _ensure_link(self) -> WsLink:
        if self._link is not None and not self._link.alive:
            err = self._link.error
            self.close()
            self._seg_start, self._cap_sent = None, False
            raise ConnectionError(f"Scribe socket lost: {err!r}")
        if self._link is None:
            if time.monotonic() < self._retry_at:
                raise ConnectionError("Scribe unreachable (retrying shortly)")
            try:
                self._link = self._e.connect()
            except ConnectionError:
                self._retry_at = time.monotonic() + RETRY_GAP_S
                raise
        return self._link

    def _commit(self) -> None:
        # An empty chunk with commit=True finalizes the line (there is no separate commit message).
        self._link.send({"message_type": "input_audio_chunk", "audio_base_64": "",
                         "sample_rate": SAMPLE_RATE, "commit": True})

    def _drain(self, t: float) -> list[SpeechEvent]:
        events: list[SpeechEvent] = []
        while True:
            try:
                m = self._link.inbox.get_nowait()
            except queue.Empty:
                return events
            kind = m.get("message_type")
            text = (m.get("text") or "").strip()
            if kind == "partial_transcript":
                if text:
                    if self._seg_start is None:
                        self._seg_start = t
                    events.append(SpeechEvent("partial", text, self._seg_start, self._last_end))
            elif kind in ("committed_transcript", "committed_transcript_with_timestamps"):
                if text:
                    start = self._seg_start if self._seg_start is not None else t
                    events.append(SpeechEvent("final", text, start, self._last_end))
                self._seg_start, self._cap_sent = None, False
            elif kind and kind != "session_started":
                _log.warning("scribe %s: %s", kind, m.get("message") or m.get("error") or m)
