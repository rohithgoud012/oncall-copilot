"""Live guidance engine: gated turns to a persistent Haiku session, with rotation and recovery.

All session use (send, close, respawn) happens on one worker thread, so End call and
rotation can never race a send. Claude problems pause guidance; they never stop capture.
"""
from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field, replace

from oncall_copilot.brain.activity import STILL_SPEAKING, ActivityKind, ClaudeActivity
from oncall_copilot.brain.claude_cli import CallResult, LiveSession
from oncall_copilot.brain.gates import TurnGate
from oncall_copilot.brain.health import HealthStatus, Level
from oncall_copilot.brain.prompts import build_deep_line, build_seed_message, build_turn_message
from oncall_copilot.brain.schemas import DeepReply, LiveReply, NextAction, parse_live_reply
from oncall_copilot.config import Settings
from oncall_copilot.kb.base import KnowledgeSource, SentTracker, Snippet
from oncall_copilot.session.models import CaseState, Segment, Speaker

PAUSED_MESSAGE = "Guidance paused — transcript still recording"
PREWARM_INSTRUCTION = 'Call is starting. Reply with exactly {"chg":0} and nothing else.'

_LINE_MAX = 400       # chars per transcript line in a turn
_BODY_MAX = 2400      # turn body; plus a <=1500 seed stays under 4000
_SNIPPET_MAX = 600
_TICKET_MAX = 3000


@dataclass(frozen=True)
class GuidanceUpdate:
    say: str | None
    next: NextAction | None
    cue: str | None
    alt: list[str] = field(default_factory=list)
    call_type: str | None = None
    facts: list[str] = field(default_factory=list)
    kb: bool = False
    tech: str | None = None


@dataclass(frozen=True)
class GuidanceStatus:
    paused: bool
    message: str


class LiveGuide:
    def __init__(
        self,
        session_factory: Callable[[], LiveSession],
        gate: TurnGate,
        kb: KnowledgeSource,
        state: CaseState,
        s: Settings,
        on_update: Callable[[GuidanceUpdate], None],
        on_status: Callable[[GuidanceStatus], None],
        on_needs_deeper: Callable[[], None],
        on_result: Callable[[CallResult], None],
        auth_check: Callable[[], HealthStatus] | None = None,
        state_lock: threading.RLock | None = None,
        on_activity: Callable[[ClaudeActivity], None] = lambda a: None,
    ) -> None:
        self._factory, self._gate, self._kb, self.state, self._s = session_factory, gate, kb, state, s
        self._on_update, self._on_status = on_update, on_status
        self._on_needs_deeper, self._on_result = on_needs_deeper, on_result
        self._auth_check = auth_check
        self._on_activity = on_activity
        self._model = s.claude.stages["live"].model
        self._state_lock = state_lock if state_lock is not None else threading.RLock()
        self._sent = SentTracker()
        self._lock = threading.Lock()
        self._pending: list[Segment] = []   # not yet sent to Claude
        self._history: list[Segment] = []   # already sent
        self._recent_client: list[str] = []
        self._deep_note = ""                # one [DEEP] line for the next turn
        self._ticket = ""                   # for the rotation seed
        self._inflight = False
        self._connecting = False
        self._ended = False
        self.paused = False
        self.generation = 0
        self._session: LiveSession | None = None  # worker-thread only
        self._jobs: queue.Queue = queue.Queue()
        self._worker = threading.Thread(target=self._run, name="live-guide", daemon=True)
        self._worker.start()

    # ---------------- public API (any thread) ----------------

    def begin(self, ticket_context: str) -> bool:
        """Start the session and send the pre-warm turn. False means run transcript-only."""
        self._ticket = ticket_context[:_TICKET_MAX]
        gen = self.generation
        self._connecting = True
        return bool(self._submit(lambda: self._connect(lambda: self._begin(ticket_context, gen))).result())

    @property
    def busy(self) -> bool:
        """True while a turn or the connect is in flight."""
        return self._inflight or self._connecting

    def on_segment(self, seg: Segment) -> None:
        with self._lock:
            self._pending.append(seg)
            if seg.speaker == "client":
                self._recent_client = (self._recent_client + [seg.text])[-3:]
        self._gate.note_client_segment(seg)

    def note_deep(self, reply: DeepReply) -> None:
        """Queue one compact line about a deep analysis for the next turn. It never
        triggers a turn by itself; a newer analysis replaces an unsent one."""
        line = build_deep_line([h.text for h in reply.hypotheses], reply.next_steps)
        if line:
            with self._lock:
                self._deep_note = line

    def tick(self, now: float, engineer_speaking: bool, client_speaking: bool) -> None:
        if not self._s.gates.auto_answer:
            return
        with self._lock:
            if self._ended or self.paused or self._inflight or not self._pending:
                return
            if not self._gate.ready(now, engineer_speaking, client_speaking):
                return
            self._inflight = True
            new, self._pending = self._pending, []
        self._gate.mark_fired(now)
        gen = self.generation
        self._jobs.put(lambda: self._turn_job(new, [], False, gen))

    def answer_now(self, partials: Mapping[Speaker, str]) -> bool:
        """Engineer pressed Answer: send unsent finals plus the in-progress partials, then [HELP].

        False (nothing queued) when ended, paused, or a turn or connect is in flight."""
        with self._lock:
            if self._ended or self.paused or self.busy:
                return False
            self._inflight = True
            new, self._pending = self._pending, []
        snap = [Segment(sp, 0.0, 0.0, txt)
                for sp in ("client", "engineer") if (txt := partials.get(sp, "").strip())]
        gen = self.generation
        self._jobs.put(lambda: self._turn_job(new, snap, True, gen))
        return True

    def recheck(self) -> bool:
        """While paused: auth check plus a respawn. True means guidance resumed."""
        if self._ended:
            return False
        if not self.paused:
            return True
        gen = self.generation
        self._connecting = True
        return bool(self._submit(lambda: self._connect(lambda: self._recheck(gen))).result())

    def end(self) -> None:
        self.generation += 1
        self._ended = True
        self._jobs.put(self._close_session)
        self._jobs.put(None)

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Block until queued work finishes (used by tests and shutdown)."""
        if not self._worker.is_alive():
            return True
        done = threading.Event()
        self._jobs.put(done.set)
        return done.wait(timeout)

    # ---------------- worker plumbing ----------------

    def _submit(self, fn: Callable[[], object]) -> Future:
        fut: Future = Future()

        def job() -> None:
            try:
                fut.set_result(fn())
            except Exception:  # noqa: BLE001 - never let a job kill the worker
                fut.set_result(False)

        self._jobs.put(job)
        return fut

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                job()
            except Exception:  # noqa: BLE001
                pass

    # ---------------- session handling (worker thread only) ----------------

    def _close_session(self) -> None:
        sess, self._session = self._session, None
        if sess is not None:
            try:
                sess.close()
            except Exception:  # noqa: BLE001
                pass

    def _new_session(self) -> LiveSession:
        self._close_session()
        sess = self._factory()
        try:
            sess.start()
        except Exception:  # noqa: BLE001
            pass
        self._session = sess
        self._sent.reset()
        return sess

    def _send(self, sess: LiveSession, msg: str) -> CallResult:
        try:
            res = sess.send(msg)
        except Exception as e:  # noqa: BLE001
            res = CallResult(False, None, "other", str(e))
        self._safe(lambda: self._on_result(res))
        return res

    def _emit(self, kind: ActivityKind, phase: str, sent: str = "", res: CallResult | None = None) -> None:
        act = (ClaudeActivity(kind, "start", self._model, sent=sent) if phase == "start"
               else ClaudeActivity(kind, "end", self._model,
                                   ok=bool(res and res.ok), usage=res.usage if res else None))
        self._safe(lambda: self._on_activity(act))

    def _connect(self, fn: Callable[[], bool]) -> bool:
        try:
            return fn()
        finally:
            self._connecting = False

    def _send_tracked(self, kind: ActivityKind, sess: LiveSession, msg: str) -> CallResult:
        """One send bracketed by exactly one start and one end event (even if send raises)."""
        self._emit(kind, "start")
        res = CallResult(False, None, "other", "send failed")
        try:
            res = self._send(sess, msg)
        finally:
            self._emit(kind, "end", res=res)
        return res

    def _safe(self, fn: Callable[[], object]) -> None:
        try:
            fn()
        except Exception:  # noqa: BLE001 - a callback must not break the call
            pass

    def _seed(self) -> str:
        with self._lock:
            last = list(self._history[-6:])
        with self._state_lock:
            return build_seed_message(self.state, last, self._ticket)

    def _begin(self, ticket: str, gen: int) -> bool:
        sess = self._new_session()
        msg = build_turn_message([], [], ticket_context=ticket[:_TICKET_MAX]) + "\n" + PREWARM_INSTRUCTION
        res = self._send_tracked("connect", sess, msg)
        if gen != self.generation:
            return False
        if not res.ok:
            self._pause()
            return False
        return True

    def _turn_job(self, new: list[Segment], partials: list[Segment], forced: bool, gen: int) -> None:
        started = False
        res: CallResult | None = None
        try:
            if gen != self.generation:
                return
            seed = self._seed()  # history before this turn's new lines
            with self._lock:
                deep, self._deep_note = self._deep_note, ""
            sess, fresh = self._session, False
            if sess is None or not sess.alive or sess.turns >= self._s.gates.rotation_turns:
                sess, fresh = self._new_session(), True  # rotation (or dead session)
            # snippets are chosen after any rotation: the sent-tracker is per session
            body = self._body(new, self._kb_snippets(), forced, deep, partials)
            with self._lock:
                self._history.extend(new)
                del self._history[:-50]
            msg = seed + "\n" + body if fresh else body
            self._emit("answer", "start", sent=msg)
            started = True
            res = self._send(sess, msg)
            if not res.ok and gen == self.generation:
                if sess.alive:
                    res = self._send(sess, msg)  # retry once on the same session
                if not res.ok and gen == self.generation:
                    sess = self._new_session()   # respawn with the seed
                    res = self._send(sess, seed + "\n" + body)
            # the call is over: end is emitted even if End call drops the result below
            started = False
            self._emit("answer", "end", res=res)
            if gen != self.generation:
                return  # End call pressed mid-turn: drop the late result
            if not res.ok:
                self._pause()
                return
            self._handle_reply(res.text or "")
        finally:
            if started:  # an exception escaped between start and end
                self._emit("answer", "end", res=res)
            self._inflight = False

    def _handle_reply(self, text: str) -> None:
        reply: LiveReply | None = parse_live_reply(text)
        if reply is None:
            return
        with self._state_lock:
            self.state.merge_live(reply)
        if reply.needs_deeper:
            self._safe(self._on_needs_deeper)
        if reply.chg:
            upd = GuidanceUpdate(
                say=reply.say, next=reply.next, cue=reply.cue, alt=list(reply.alt),
                call_type=reply.type, facts=list(reply.facts), tech=reply.tech,
                kb=bool(reply.next and reply.next.src.startswith("kb:")),
            )
            self._safe(lambda: self._on_update(upd))

    def _pause(self) -> None:
        self._close_session()
        self.paused = True
        self._safe(lambda: self._on_status(GuidanceStatus(True, PAUSED_MESSAGE)))

    def _recheck(self, gen: int) -> bool:
        if self._auth_check is not None:
            try:
                if self._auth_check().level is not Level.GREEN:
                    return False
            except Exception:  # noqa: BLE001
                return False
        sess = self._new_session()
        res = self._send_tracked("connect", sess, self._seed())
        if gen != self.generation:
            return False
        if not res.ok:
            self._close_session()
            return False
        self.paused = False
        self._safe(lambda: self._on_status(GuidanceStatus(False, "")))
        self._handle_reply(res.text or "")
        return True

    # ---------------- message building ----------------

    def _kb_snippets(self) -> list[Snippet]:
        with self._lock:
            parts = list(self._recent_client)
        with self._state_lock:
            hyp = next((h.get("text", "") for h in self.state.hypotheses if h.get("text")), "")
        query = " ".join(parts + ([hyp] if hyp else [])).strip()
        if not query:
            return []
        try:
            found = self._kb.search(query, 3)
        except Exception:  # noqa: BLE001
            return []
        fresh = self._sent.filter_new(list(found))[:3]
        return [replace(sn, text=sn.text[:_SNIPPET_MAX]) for sn in fresh]

    @staticmethod
    def _body(new: list[Segment], snips: list[Snippet], forced: bool, deep: str = "",
              partials: Sequence[Segment] = ()) -> str:
        """Build the turn within _BODY_MAX without ever slicing the finished text, so the
        trailing [HELP] and the " (still speaking)" suffix always survive. Over budget it
        drops the oldest lines (keeping one), then the lowest-ranked snippets, then shortens
        the [DEEP] line, then the line and partial texts."""
        segs = [replace(sg, text=sg.text[:_LINE_MAX]) for sg in new]
        tail = [replace(sg, text=sg.text[:_LINE_MAX]) for sg in partials]
        snips = list(snips)

        def build() -> str:
            live = [replace(sg, text=sg.text + STILL_SPEAKING) for sg in tail]
            return build_turn_message(segs + live, snips, forced=forced, deep=deep)

        body = build()
        while len(body) > _BODY_MAX and len(segs) > 1:
            segs.pop(0)  # oldest unsent lines first
            body = build()
        while len(body) > _BODY_MAX and snips:
            snips.pop()  # lowest-ranked snippet last in the list
            body = build()
        if len(body) > _BODY_MAX and deep:
            keep = len(deep) - (len(body) - _BODY_MAX)
            deep = deep[:keep] if keep > len("[DEEP] ") else ""
            body = build()
        while len(body) > _BODY_MAX:  # trim the longest line or partial text
            group, i = max(((g, k) for g in (segs, tail) for k in range(len(g))),
                           key=lambda gk: len(gk[0][gk[1]].text), default=([], -1))
            if i < 0 or not group[i].text:
                break
            text = group[i].text
            group[i] = replace(group[i], text=text[:max(0, len(text) - (len(body) - _BODY_MAX))])
            body = build()
        return body
