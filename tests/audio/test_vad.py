import numpy as np

from oncall_copilot.audio.vad import SileroDetector

FRAME = 480
DUR = FRAME / 16000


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
