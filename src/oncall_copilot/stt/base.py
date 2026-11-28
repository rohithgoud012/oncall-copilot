"""Speech interfaces: the streaming engine (new) and the legacy batch Transcriber."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray, prompt_hint: str = "") -> str:
        """Transcribe float32 mono 16 kHz audio; prompt_hint biases vocabulary."""
        ...


@dataclass(frozen=True)
class SpeechEvent:
    kind: Literal["partial", "final"]
    text: str
    start: float  # source time of the line's first speech
    end: float    # source time of the last audio fed when emitted


class SpeechStream(Protocol):
    def accept(self, pcm: np.ndarray, t: float) -> list[SpeechEvent]:
        """Feed float32 mono 16 kHz audio; t is the source time of its first sample."""
        ...

    def flush(self) -> list[SpeechEvent]:
        """Finalize an in-progress line (end of source / device error). The stream stays usable afterwards."""
        ...


class SpeechEngine(Protocol):
    def new_stream(self) -> SpeechStream: ...
