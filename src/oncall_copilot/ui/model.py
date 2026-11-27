"""Panel view model: all UI state, rendered to one plain dict for the web view."""
from __future__ import annotations

import re
import threading
import time
from typing import Callable, Literal

from oncall_copilot.brain.health import HealthStatus, Level
from oncall_copilot.brain.live import GuidanceStatus, GuidanceUpdate
from oncall_copilot.brain.schemas import DeepReply, Report
from oncall_copilot.session.models import Segment

Mode = Literal["idle", "live", "post_call"]
WRITING_REPORT = "Writing report..."
NOTICE_S = 5.0  # a transient notice (e.g. "Audio device changed") shows this long


def _empty_post() -> dict:
    return {"summary": "", "next_steps": [], "email": "", "ticket_note": "", "report_pending": False}


def _three_lines(summary: str) -> str:
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", summary.strip()) if s]
    if len(sentences) > 3:
        sentences = sentences[:2] + [" ".join(sentences[2:])]
    return "\n".join(sentences)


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
        self._notice: str | None = None
        self._notice_until = 0.0
        self._drawer_open = False
        self._transcript_only = False
        self._transcript: list[dict] = []
        self._post = _empty_post()
        self._reset_guidance()

    def _reset_guidance(self) -> None:
        self._say = ""
        self._next = {"kind": "", "text": "", "kb": False}
        self._guidance_cue: str | None = None
        self._status_cue: str | None = None
        self._alt: list[str] = []
        self._facts: list[str] = []
        self._likely = ""
        self._steps: list[str] = []
        self._done: list[str] = []
        self._changed_fields: list[str] = []
        self._pending_guidance: GuidanceUpdate | None = None
        self._pending_deep: DeepReply | None = None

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
            self._cue = self._notice = None
            self._drawer_open = False
            self.engineer_speaking = False
            self._post = _empty_post()
            self._reset_guidance()
        self._changed()

    def show_post_call(self) -> None:
        """End of a live call: clear the live view and show the report placeholder."""
        with self._lock:
            self.mode = "post_call"
            self._started = None
            self._transcript_only = False
            self._transcript = []
            self._cue = self._notice = None
            self._drawer_open = False
            self.engineer_speaking = False
            self._post = {**_empty_post(), "summary": WRITING_REPORT}
            self._reset_guidance()
        self._changed()

    def set_report(self, r: Report) -> None:
        with self._lock:
            if self.mode != "post_call":
                return
            self._post = {
                "summary": _three_lines(r.summary),
                "next_steps": [{"text": s.text, "owner": s.owner} for s in r.next_steps],
                "email": r.client_email, "ticket_note": r.ticket_note, "report_pending": False}
        self._changed()

    def set_report_pending(self, pending: bool = True) -> None:
        """True: Claude was unavailable (show Generate report). False: retry under way."""
        with self._lock:
            if self.mode != "post_call":
                return
            self._post = {**_empty_post(),
                          "summary": "" if pending else WRITING_REPORT, "report_pending": pending}
        self._changed()

    def end_call(self) -> None:
        with self._lock:
            self.mode = "idle"
            self._post = _empty_post()
            self._started = None
            self._transcript_only = False
            self._transcript = []
            self._cue = self._notice = None
            self._drawer_open = False
            self.engineer_speaking = False
            self._reset_guidance()
        self._changed()

    def set_transcript_only(self, b: bool) -> None:
        with self._lock:
            self._transcript_only = b
        self._changed()

    def add_segment(self, seg: Segment) -> None:
        with self._lock:
            self._transcript.append({"speaker": seg.speaker, "text": seg.text})
        self._changed()

    def set_engineer_speaking(self, b: bool) -> None:
        with self._lock:
            self.engineer_speaking = b
            if not b:
                self._flush_pending()
        self._changed()

    # -- guidance: nothing changes on screen while the engineer is speaking ----
    def apply_guidance(self, u: GuidanceUpdate) -> None:
        with self._lock:
            if self.mode != "live":
                return  # late result after End call
            self._pending_guidance = u  # only the latest pending update survives
            self._flush_pending()
        self._changed()

    def apply_deep(self, r: DeepReply) -> None:
        with self._lock:
            if self.mode != "live":
                return
            self._pending_deep = r
            self._flush_pending()
        self._changed()

    def apply_status(self, st: GuidanceStatus) -> None:
        """Paused/resumed uses the cue line; a connectivity warning is not held back."""
        with self._lock:
            if self.mode != "live":
                return
            self._status_cue = st.message if st.paused else None
        self._changed()

    def mark_asked(self, text: str) -> None:
        key = " ".join(text.lower().split())
        with self._lock:
            self._alt = [a for a in self._alt if " ".join(a.lower().split()) != key]
        self._changed()

    def _flush_pending(self) -> None:
        if self.engineer_speaking:
            return
        u, self._pending_guidance = self._pending_guidance, None
        if u is not None:
            changed: list[str] = []
            if u.say is not None and u.say != self._say:
                self._say = u.say
                changed.append("say")
            if u.next is not None:
                nxt = {"kind": u.next.kind, "text": u.next.text, "kb": bool(u.kb)}
                if nxt != self._next:
                    self._next = nxt
                    changed.append("next")
            elif self._next["kb"] != u.kb:
                self._next = {**self._next, "kb": bool(u.kb)}
            self._guidance_cue = u.cue
            self._alt = list(u.alt)
            seen = {f.lower() for f in self._facts}
            self._facts += [f for f in u.facts if f.lower() not in seen]
            self._changed_fields = changed
        d, self._pending_deep = self._pending_deep, None
        if d is not None:
            self._likely = d.hypotheses[0].text if d.hypotheses else ""
            self._steps = list(d.next_steps)
            self._done = list(d.ruled_out)

    def set_cue(self, text: str | None) -> None:
        with self._lock:
            self._cue = text
        self._changed()

    def set_notice(self, text: str, ttl_s: float = NOTICE_S) -> None:
        """A transient cue: shown for `ttl_s`, then the regular cue line comes back."""
        with self._lock:
            self._notice = text
            self._notice_until = self._clock() + ttl_s
        t = threading.Timer(ttl_s + 0.05, self._changed)  # re-render once it has expired
        t.daemon = True
        t.start()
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
            notice = self._notice if self._clock() < self._notice_until else None
            timer = 0
            if self.mode == "live" and self._started is not None:
                timer = int(self._clock() - self._started)
            return {
                "mode": self.mode,
                "status": status,
                "timer_s": timer,
                "say": self._say,
                "next": dict(self._next),
                "cue": self._status_cue or notice or self._cue or self._guidance_cue,
                "changed": list(self._changed_fields),
                "drawer_open": self._drawer_open,
                "drawer": {
                    "alt": list(self._alt),
                    "troubleshooting": {"likely": self._likely, "steps": list(self._steps),
                                        "done": list(self._done)},
                    "facts": list(self._facts),
                    "transcript": list(self._transcript),
                },
                "transcript_only": self._transcript_only,
                "post": {**self._post, "next_steps": [dict(s) for s in self._post["next_steps"]]},
            }
