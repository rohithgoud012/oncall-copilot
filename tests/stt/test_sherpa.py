import os
import wave
from pathlib import Path

import numpy as np
import pytest

from oncall_copilot.stt.acquire import is_ready

MODEL_DIR = (Path(os.environ.get("APPDATA", "")) / "OnCallCopilot" / "models" /
             "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25")
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "speech_16k.wav"
SR = 16000
CHUNK = SR // 10

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not is_ready(MODEL_DIR), reason="speech model not downloaded")]


def read_wav() -> np.ndarray:
    with wave.open(str(FIXTURE)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def feed(st, audio, t0=0.0):
    events = []
    for i in range(0, len(audio), CHUNK):
        events += st.accept(audio[i:i + CHUNK], t0 + i / SR)
    return events


@pytest.fixture(scope="module")
def engine():
    from oncall_copilot.stt.sherpa_streaming import SherpaEngine
    return SherpaEngine(MODEL_DIR, endpoint_silence_s=1.0, max_line_s=20.0)


def test_streams_partials_then_one_final_on_fixture(engine):
    audio = read_wav()
    st = engine.new_stream()
    events = feed(st, audio) + feed(st, np.zeros(2 * SR, np.float32), len(audio) / SR)
    kinds = [e.kind for e in events]
    assert "partial" in kinds and kinds.count("final") >= 1
    assert all(e.text == e.text.strip() and e.text for e in events)
    assert not any(e.text.isupper() and len(e.text) > 3 for e in events)
    assert all(e.end >= e.start >= 0 for e in events)


def test_flush_turns_partial_into_final(engine):
    audio = read_wav()
    st = engine.new_stream()
    events = feed(st, audio[: int(2.6 * SR)])  # mid-sentence: speech starts ~1.7 s
    assert any(e.kind == "partial" for e in events) and not any(e.kind == "final" for e in events)
    out = st.flush()
    assert [e.kind for e in out] == ["final"] and out[0].text
    assert st.flush() == []


def test_stream_usable_after_flush(engine):
    audio = read_wav()
    st = engine.new_stream()
    feed(st, audio[: int(2.6 * SR)])
    assert [e.kind for e in st.flush()] == ["final"]
    events = feed(st, audio, 10.0) + feed(st, np.zeros(2 * SR, np.float32), 10.0 + len(audio) / SR)
    kinds = [e.kind for e in events]
    assert "partial" in kinds and "final" in kinds
    assert all(e.start >= 10.0 for e in events)
