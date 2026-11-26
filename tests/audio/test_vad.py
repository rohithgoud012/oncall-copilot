import numpy as np

from oncall_copilot.audio.capture import AudioFrame
from oncall_copilot.audio.vad import Segmenter, SileroDetector

FRAME = 480
DUR = FRAME / 16000


class FakeDetector:
    """Scripted detector: returns the next scripted flag per call."""

    def __init__(self, flags):
        self.flags = list(flags)
        self.i = 0

    def is_speech(self, pcm):
        flag = self.flags[self.i]
        self.i += 1
        return flag


def run(flags, **kw):
    seg = Segmenter(FakeDetector(flags), **kw)
    out = []
    for i, _ in enumerate(flags):
        pcm = np.full(FRAME, 0.1, dtype=np.float32)
        out += seg.push(AudioFrame("client", pcm, i * DUR))
    return seg, out


def test_utterance_ends_after_600ms_silence():
    seg, out = run([True] * 33 + [False] * 20)
    assert len(out) == 1
    assert out[0].speaker == "client"
    assert out[0].start == 0.0
    assert abs(out[0].end - 1.0) < 0.05
    assert len(out[0].audio) == 33 * FRAME
    assert not seg.in_speech


def test_short_pause_does_not_split():
    seg, out = run([True] * 20 + [False] * 10 + [True] * 20)
    assert out == []
    assert len(seg.flush()) == 1


def test_split_at_15s():
    seg, out = run([True] * 534)
    out += seg.flush()
    assert len(out) == 2
    assert abs(out[0].end - out[0].start - 15.0) < 0.05


def test_in_speech_flag():
    seg = Segmenter(FakeDetector([False, True, True]))
    pcm = np.zeros(FRAME, dtype=np.float32)
    seg.push(AudioFrame("client", pcm, 0.0))
    assert not seg.in_speech
    seg.push(AudioFrame("client", pcm, DUR))
    assert seg.in_speech
    assert seg.flush()[0].start == DUR
    assert not seg.in_speech


def test_silero_real_model_silence():
    det = SileroDetector()
    silence = np.zeros(FRAME, dtype=np.float32)
    assert all(det.is_speech(silence) is False for _ in range(5))


def _load_speech():
    import wave
    from pathlib import Path

    path = Path(__file__).parents[1] / "fixtures" / "speech_16k.wav"
    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        raw = w.readframes(w.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    n = len(pcm) // FRAME * FRAME
    return pcm[:n].reshape(-1, FRAME)


def test_silero_real_model_detects_speech():
    det = SileroDetector()
    flags = [det.is_speech(f) for f in _load_speech()]
    assert sum(flags) >= len(flags) * 0.4


def test_segmenter_with_silero_yields_utterance_then_silence():
    seg = Segmenter(SileroDetector())
    frames = list(_load_speech()) + [np.zeros(FRAME, dtype=np.float32)] * 30
    out = []
    for i, pcm in enumerate(frames):
        out += seg.push(AudioFrame("client", pcm, i * DUR))
    assert len(out) >= 1
    assert out[0].end > out[0].start
    assert not seg.in_speech
