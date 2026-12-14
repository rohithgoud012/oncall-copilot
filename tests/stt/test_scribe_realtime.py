"""Scribe realtime backend against a local fake websocket server (no network, no key)."""
import asyncio
import json
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest
import websockets

from oncall_copilot.config import load_settings
from oncall_copilot.stt import make_engine
from oncall_copilot.stt.scribe_realtime import ScribeEngine

ROOT = Path(__file__).resolve().parents[2]
FRAME = 480  # 30 ms at 16 kHz
PCM = np.full(FRAME, 0.5, np.float32)


class FakeScribe:
    """Records what the client sends; the test pushes server messages with say()."""

    def __init__(self):
        self.received: list[dict] = []
        self.path = ""
        self.headers = None
        self._ws = None
        self._loop = None
        self._ready = threading.Event()
        threading.Thread(target=lambda: asyncio.run(self._serve()), daemon=True).start()
        assert self._ready.wait(5)

    @property
    def base(self):
        return f"ws://127.0.0.1:{self.port}/v1/speech-to-text/realtime"

    async def _serve(self):
        async def handler(ws):
            self._ws = ws
            self.path = ws.request.path
            self.headers = ws.request.headers
            async for raw in ws:
                self.received.append(json.loads(raw))

        self._loop = asyncio.get_running_loop()
        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            self.port = server.sockets[0].getsockname()[1]
            self._ready.set()
            await asyncio.Future()

    def say(self, **msg):
        assert wait_for(lambda: self._ws is not None)
        asyncio.run_coroutine_threadsafe(self._ws.send(json.dumps(msg)), self._loop).result(3)

    def commits(self):
        return [m for m in self.received if m.get("commit")]

    def audio(self):
        return [m for m in self.received if m.get("audio_base_64")]


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def engine(srv, **kw):
    return ScribeEngine("xi-test", base_url=srv.base, **kw)


def test_connect_url_carries_model_format_vad_and_keyterms():
    srv = FakeScribe()
    s = engine(srv, endpoint_silence_s=0.8, keywords=["Palm's Casino", "  ", "SSID"],
               language="en").new_stream()
    s.accept(PCM, 0.0)
    assert wait_for(lambda: srv.audio())
    q = parse_qs(urlparse("ws://x" + srv.path).query)
    assert q["model_id"] == ["scribe_v2_realtime"]
    assert q["audio_format"] == ["pcm_16000"]
    assert q["commit_strategy"] == ["vad"]
    assert q["vad_silence_threshold_secs"] == ["0.8"]
    assert q["language_code"] == ["en"]
    assert q["keyterms"] == ["Palm's Casino", "SSID"]
    assert srv.headers["xi-api-key"] == "xi-test"
    s.close()


def test_audio_chunks_are_16k_pcm16_base64():
    srv = FakeScribe()
    s = engine(srv).new_stream()
    s.accept(PCM, 0.0)
    assert wait_for(lambda: srv.audio())
    m = srv.audio()[0]
    assert m["message_type"] == "input_audio_chunk" and m["sample_rate"] == 16000
    import base64
    raw = base64.b64decode(m["audio_base_64"])
    assert len(raw) == FRAME * 2
    assert np.frombuffer(raw, "<i2")[0] == pytest.approx(0.5 * 32767, abs=1)
    s.close()


def test_partials_then_committed_final_with_times():
    srv = FakeScribe()
    s = engine(srv).new_stream()
    s.accept(PCM, 0.0)
    srv.say(message_type="partial_transcript", text="I'm calling from")
    srv.say(message_type="partial_transcript", text="I'm calling from Palm's Casino")
    srv.say(message_type="committed_transcript", text="I'm calling from Palm's Casino.")
    events, t = [], [0.03]

    def poll():
        t[0] += 0.03
        events.extend(s.accept(PCM, t[0]))
        return any(e.kind == "final" for e in events)

    assert wait_for(poll)
    assert [e.kind for e in events][-1] == "final"
    final = events[-1]
    assert final.text == "I'm calling from Palm's Casino."
    assert final.start < final.end
    assert [e.text for e in events if e.kind == "partial"][-1].endswith("Casino")
    s.close()


def test_keepalive_empty_partials_and_empty_commits_are_ignored():
    srv = FakeScribe()
    s = engine(srv).new_stream()
    s.accept(PCM, 0.0)
    srv.say(message_type="partial_transcript", text="")
    srv.say(message_type="committed_transcript", text="")
    srv.say(message_type="session_started")
    time.sleep(0.2)
    assert s.accept(PCM, 0.03) == []
    s.close()


def test_flush_commits_line_in_progress_and_returns_final():
    srv = FakeScribe()
    s = engine(srv).new_stream()
    s.accept(PCM, 0.0)
    srv.say(message_type="partial_transcript", text="room three two one")
    time.sleep(0.2)
    s.accept(PCM, 0.03)  # the partial is picked up
    done = []
    threading.Thread(target=lambda: done.append(s.flush()), daemon=True).start()
    assert wait_for(lambda: srv.commits())
    srv.say(message_type="committed_transcript", text="Room 321.")
    assert wait_for(lambda: done)
    assert [e.text for e in done[0] if e.kind == "final"] == ["Room 321."]
    s.close()


def test_flush_with_nothing_in_progress_does_not_commit():
    srv = FakeScribe()
    s = engine(srv).new_stream()
    s.accept(PCM, 0.0)
    assert wait_for(lambda: srv.audio())
    assert s.flush() == []
    assert srv.commits() == []
    s.close()


def test_overlong_line_is_committed_by_hand_once():
    srv = FakeScribe()
    s = engine(srv, max_line_s=0.1).new_stream()
    s.accept(PCM, 0.0)
    srv.say(message_type="partial_transcript", text="going on and on")
    time.sleep(0.2)
    for i in range(1, 12):
        s.accept(PCM, i * 0.03)
        time.sleep(0.02)
    assert wait_for(lambda: len(srv.commits()) == 1)
    time.sleep(0.2)
    assert len(srv.commits()) == 1
    s.close()


def test_dropped_socket_raises_then_reconnects_on_next_frame():
    srv = FakeScribe()
    s = engine(srv).new_stream()
    s.accept(PCM, 0.0)
    assert wait_for(lambda: srv.audio())
    s._link.close()
    assert wait_for(lambda: not s._link.alive)
    with pytest.raises(ConnectionError):
        s.accept(PCM, 0.03)
    s.accept(PCM, 0.06)  # a fresh socket
    assert wait_for(lambda: s._link is not None and s._link.alive)
    s.close()


def test_unreachable_server_raises_and_backs_off():
    eng = ScribeEngine("xi-test", base_url="ws://127.0.0.1:1/x")
    s = eng.new_stream()
    with pytest.raises(ConnectionError):
        s.accept(PCM, 0.0)
    t0 = time.monotonic()
    with pytest.raises(ConnectionError, match="retrying"):
        s.accept(PCM, 0.03)
    assert time.monotonic() - t0 < 0.5  # no second connect attempt inside the back-off window


def test_engine_needs_a_key():
    with pytest.raises(RuntimeError, match="no ElevenLabs key"):
        ScribeEngine("")


def test_make_engine_reads_key_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "xi-test")
    s = load_settings(ROOT)
    s.paths.data_dir = tmp_path
    s.stt.keywords = ["Palm's Casino"]
    eng = make_engine(s)
    assert isinstance(eng, ScribeEngine) and "keyterms=Palm" in eng.url
