"""Decides when a live-guidance request is worth sending. Pure logic, no I/O."""
from __future__ import annotations

import re
from collections.abc import Sequence

from oncall_copilot.session.models import Segment

DEFAULT_BACKCHANNEL = (
    "ok", "okay", "yeah", "yes", "sure", "mm-hmm", "mhm", "uh-huh", "right",
    "thanks", "thank you", "one sec", "hold on", "got it",
)

_NON_WORD = re.compile(r"[^a-z0-9]+")


def _normalize(text: str) -> str:
    """Lowercase, treat punctuation as a word break, collapse whitespace."""
    return " ".join(_NON_WORD.sub(" ", text.lower()).split())


def is_backchannel(
    text: str,
    min_words: int = 4,
    phrases: Sequence[str] = DEFAULT_BACKCHANNEL,
) -> bool:
    """True for short non-questions and for listed filler phrases."""
    norm = _normalize(text)
    if len(norm.split()) < min_words and "?" not in text:
        return True
    return norm in {_normalize(p) for p in phrases}


class TurnGate:
    """Tracks client speech and fire history to decide when an automatic turn may run."""

    def __init__(self, min_gap_s: float = 6.0, quiet_s: float = 1.0, min_words: int = 4,
                 phrases: Sequence[str] = DEFAULT_BACKCHANNEL) -> None:
        self._min_gap_s = min_gap_s
        self._quiet_s = quiet_s
        self._min_words = min_words
        self._phrases = tuple(phrases)
        self._last_client_end: float | None = None
        self._last_fire: float | None = None
        self._armed = False
        self._forced = False

    def note_client_segment(self, seg: Segment) -> None:
        if seg.speaker != "client":
            return
        self._last_client_end = seg.end
        if not is_backchannel(seg.text, self._min_words, self._phrases):
            self._armed = True

    def ready(self, now: float, engineer_speaking: bool, client_speaking: bool) -> bool:
        if self._forced:
            return True
        if not self._armed or engineer_speaking or client_speaking:
            return False
        if self._last_client_end is not None and now - self._last_client_end < self._quiet_s:
            return False
        if self._last_fire is not None and now - self._last_fire < self._min_gap_s:
            return False
        return True

    def mark_fired(self, now: float) -> None:
        self._last_fire = now
        self._armed = False
        self._forced = False

    def force(self) -> None:
        self._forced = True


def gate_from_settings(g) -> TurnGate:
    """The gate built from the `gates:` settings section (app and replay share this)."""
    return TurnGate(g.min_gap_s, g.quiet_s, min_words=g.min_words, phrases=g.backchannels)
