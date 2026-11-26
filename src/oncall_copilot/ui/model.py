"""Panel view model: all UI state, rendered to one plain dict for the web view."""
from __future__ import annotations

import threading
import time
from typing import Callable, Literal

from oncall_copilot.brain.health import HealthStatus, Level
from oncall_copilot.session.models import Segment

Mode = Literal["idle", "live", "post_call"]


class PanelModel:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.RLock()
        self._subs: list[Callable[[], None]] = []
        self.mode: Mode = "idle"
        self.engineer_speaking = False
        self._health: HealthStatus | None = None
        self._started: float | None = None
        self._cue: str | None = None
        self._drawer_open = False
        self._transcript_only = False
        self._transcript: list[dict] = []

    def subscribe(self, callback: Callable[[], None]) -> None:
        self._subs.append(callback)

    def _changed(self) -> None:
        for cb in list(self._subs):
            cb()

    def set_health(self, h: HealthStatus) -> None:
        with self._lock:
            self._health = h
        self._changed()

    def start_call(self) -> None:
        with self._lock:
            self.mode = "live"
            self._started = self._clock()
            self._transcript_only = self._health is not None and self._health.level is Level.RED
            self._transcript = []
            self._cue = None
            self._drawer_open = False
            self.engineer_speaking = False
        self._changed()

    def end_call(self) -> None:
        with self._lock:
            self.mode = "idle"
            self._started = None
            self._transcript_only = False
            self._transcript = []
            self._cue = None
            self._drawer_open = False
            self.engineer_speaking = False
        self._changed()

    def add_segment(self, seg: Segment) -> None:
        with self._lock:
            self._transcript.append({"speaker": seg.speaker, "text": seg.text})
        self._changed()

    def set_engineer_speaking(self, b: bool) -> None:
        with self._lock:
            self.engineer_speaking = b
        self._changed()

    def set_cue(self, text: str | None) -> None:
        with self._lock:
            self._cue = text
        self._changed()

    def toggle_drawer(self) -> None:
        with self._lock:
            self._drawer_open = not self._drawer_open
        self._changed()

    def to_view(self) -> dict:
        with self._lock:
            h = self._health
            if h is None:
                status = {"level": "checking", "text": ""}
            else:
                status = {"level": h.level.value,
                          "text": "" if h.level is Level.GREEN else h.message}
            timer = 0
            if self.mode == "live" and self._started is not None:
                timer = int(self._clock() - self._started)
            return {
                "mode": self.mode,
                "status": status,
                "timer_s": timer,
                "say": "",
                "next": {"kind": "", "text": "", "kb": False},
                "cue": self._cue,
                "drawer_open": self._drawer_open,
                "drawer": {
                    "alt": [],
                    "troubleshooting": {"likely": "", "done": []},
                    "facts": [],
                    "transcript": list(self._transcript),
                },
                "transcript_only": self._transcript_only,
                "post": {"summary": "", "next_steps": [], "email": "", "ticket_note": ""},
            }
