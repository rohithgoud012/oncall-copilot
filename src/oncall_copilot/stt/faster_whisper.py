"""CPU int8 fallback transcriber using faster-whisper."""
from __future__ import annotations

import numpy as np


class FasterWhisperTranscriber:
    def __init__(self, model: str):
        from faster_whisper import WhisperModel

        self._name = model.removeprefix("whisper-")  # "whisper-small.en" -> "small.en"
        self._model = WhisperModel(self._name, device="cpu", compute_type="int8")

    def transcribe(self, audio: np.ndarray, prompt_hint: str = "") -> str:
        language = "en" if self._name.endswith(".en") else None
        segments, _ = self._model.transcribe(
            np.asarray(audio, dtype=np.float32),
            language=language,
            beam_size=1,
            initial_prompt=prompt_hint or None,
            condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segments).strip()
