"""Panel view model: all UI state, rendered to one plain dict for the web view."""
from __future__ import annotations

import re
import threading
import time
from typing import Callable, Literal

from oncall_copilot.brain.activity import ClaudeActivity
from oncall_copilot.brain.health import HealthStatus, Level
from oncall_copilot.brain.live import GuidanceStatus, GuidanceUpdate
from oncall_copilot.brain.schemas import DeepReply, Report
from oncall_copilot.session.models import Segment, Speaker

Mode = Literal["idle", "live", "post_call"]
WRITING_REPORT = "Writing report..."
NOTICE_S = 5.0  # a transient notice (e.g. "Audio device changed") shows this long


def _empty_post() -> dict:
    return {"summary": "", "next_steps": [], "email": "", "ticket_note": "", "report_pending": False,
            "writing": False}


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
        self._guidance_off = False  # no guide this call (speech model or audio failed)
        self._transcript_only = False
        self._transcript: list[dict] = []
        self._post = _empty_post()
        self._reset_guidance()
        self._reset_live()

    def _reset_live(self) -> None:
        self._partials = {"client": "", "engineer": ""}
        self._speaking = {"client": False, "engineer": False}
        self._busy: dict[str, dict] = {}  # kind -> {model, started}; insertion order = oldest first
        self._last: dict | None = None
        self._saw: dict | None = None
        self._saw_kind = ""
        self._deeper_hint = False
        self._lag_s = 0.0

    def _reset_guidance(self) -> None:
        self._say = ""
        self._tech = ""
        self._next = {"kind": "", "text": "", "kb": False}
        self._guidance_cue: str | None = None
        self._status_cue: str | None = None
        self._paused = False
        self._alt: list[str] = []
        self._facts: list[str] = []
        self._likely = ""
        self._steps: list[str] = []
        self._done: list[str] = []
        self._changed_fields: list[str] = []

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
            self._guidance_off = False
            self._transcript = []
            self._cue = self._notice = None
            self._drawer_open = False
            self.engineer_speaking = False
            self._reset_live()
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
            self._reset_live()
            self._post = {**_empty_post(), "summary": WRITING_REPORT, "writing": True}
            self._reset_guidance()
        self._changed()

    def set_report(self, r: Report) -> None:
        with self._lock:
            if self.mode != "post_call":
                return
            self._post = {
                "summary": _three_lines(r.summary),
                "next_steps": [{"text": s.text, "owner": s.owner} for s in r.next_steps],
                "email": r.client_email, "ticket_note": r.ticket_note, "report_pending": False,
                "writing": False}
        self._changed()

    def set_report_pending(self, pending: bool = True) -> None:
        """True: no report yet (show Generate report). False: retry under way."""
        with self._lock:
            if self.mode != "post_call":
                return
            self._post = {**_empty_post(),
                          "summary": "" if pending else WRITING_REPORT,
                          "report_pending": pending, "writing": not pending}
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
            self._reset_live()
            self._reset_guidance()
        self._changed()

    def set_guidance_off(self, b: bool) -> None:
        with self._lock:
            self._guidance_off = b
        self._changed()

    def set_transcript_only(self, b: bool) -> None:
        with self._lock:
            self._transcript_only = b
        self._changed()

    def add_segment(self, seg: Segment) -> None:
        with self._lock:
            self._transcript.append({"speaker": seg.speaker, "text": seg.text, "sent": False})
            self._partials[seg.speaker] = ""
        self._changed()

    def set_partial(self, speaker: Speaker, text: str) -> None:
        with self._lock:
            self._partials[speaker] = text
        self._changed()

    def transcript_len(self) -> int:
        with self._lock:
            return len(self._transcript)

    def mark_sent(self, n: int) -> None:
        with self._lock:
            for line in self._transcript[:n]:
                line["sent"] = True
        self._changed()

    def set_speaking(self, speaker: Speaker, on: bool) -> None:
        with self._lock:
            self._speaking[speaker] = on
            if speaker == "engineer":
                self.engineer_speaking = on
        self._changed()

    def set_deeper_hint(self, on: bool) -> None:
        with self._lock:
            self._deeper_hint = on
        self._changed()

    def set_lag(self, seconds: float) -> None:
        """Store the lag; re-render only when what is shown (whole seconds, over 2 s) changes."""
        def shown(x: float) -> int:
            return round(x) if x > 2.0 else 0
        with self._lock:
            changed = shown(seconds) != shown(self._lag_s)
            self._lag_s = seconds
        if changed:
            self._changed()

    def claude_activity(self, a: ClaudeActivity) -> None:
        with self._lock:
            if self.mode != "live":
                return  # late event after End call
            if a.phase == "start":
                self._busy.pop(a.kind, None)
                self._busy[a.kind] = {"model": a.model, "started": self._clock()}
                if a.kind in ("answer", "deep"):
                    self._saw_kind = a.kind
                    self._saw = {"kind": a.kind, "text": a.sent, "model": a.model,
                                 "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0,
                                 "wall_s": 0.0}
                if a.kind == "deep":
                    self._deeper_hint = False
            else:
                self._busy.pop(a.kind, None)
                u = a.usage
                wall_s = round(u.wall_ms / 1000, 2) if u else 0.0
                self._last = {"kind": a.kind, "ok": a.ok, "wall_s": wall_s}
                if u and self._saw is not None and a.kind == self._saw_kind:
                    self._saw.update(
                        input_tokens=u.input_tokens + u.cache_read + u.cache_creation,
                        cached_tokens=u.cache_read, output_tokens=u.output_tokens, wall_s=wall_s)
        self._changed()

    # -- guidance: shown at once (the engineer asked for it) --------------------
    def apply_guidance(self, u: GuidanceUpdate) -> None:
        with self._lock:
            if self.mode != "live":
                return  # late result after End call
            changed: list[str] = []
            if u.say is not None and u.say != self._say:
                self._say = u.say
                changed.append("say")
            if u.tech is not None and u.tech != self._tech:
                self._tech = u.tech
                changed.append("tech")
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
        self._changed()

    def apply_deep(self, r: DeepReply) -> None:
        with self._lock:
            if self.mode != "live":
                return
            self._likely = r.hypotheses[0].text if r.hypotheses else ""
            self._steps = list(r.next_steps)
            self._done = list(r.ruled_out)
        self._changed()

    def apply_status(self, st: GuidanceStatus) -> None:
        """Paused/resumed uses the cue line; a connectivity warning is not held back."""
        with self._lock:
            if self.mode != "live":
                return
            self._status_cue = st.message if st.paused else None
            self._paused = st.paused
        self._changed()

    def mark_asked(self, text: str) -> None:
        key = " ".join(text.lower().split())
        with self._lock:
            self._alt = [a for a in self._alt if " ".join(a.lower().split()) != key]
        self._changed()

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
                "tech": self._tech,
                "next": dict(self._next),
                "cue": self._status_cue or notice or self._cue or self._guidance_cue,
                "changed": list(self._changed_fields),
                "drawer_open": self._drawer_open,
                "drawer": {
                    "alt": list(self._alt),
                    "troubleshooting": {"likely": self._likely, "steps": list(self._steps),
                                        "done": list(self._done)},
                    "facts": list(self._facts),
                },
                "transcript": [dict(t) for t in self._transcript],
                "partials": dict(self._partials),
                "speaking": dict(self._speaking),
                "claude": {"busy": [{"kind": k, "model": v["model"],
                                     "elapsed_s": round(self._clock() - v["started"], 1)}
                                    for k, v in self._busy.items()],
                           "last": dict(self._last) if self._last else None},
                "saw": dict(self._saw) if self._saw else None,
                "deeper_hint": self._deeper_hint,
                "lag_s": self._lag_s,
                "transcript_only": self._transcript_only,
                "guidance": ("off" if self._transcript_only or self._guidance_off
                             else "paused" if self._paused else "on"),
                "post": {**self._post, "next_steps": [dict(s) for s in self._post["next_steps"]]},
            }
