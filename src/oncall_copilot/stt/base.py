"""Transcriber interface."""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray, prompt_hint: str = "") -> str:
        """Transcribe float32 mono 16 kHz audio; prompt_hint biases vocabulary."""
        ...
