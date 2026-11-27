"""Live guidance engine: gated turns to a persistent Haiku session, with rotation and recovery.

All session use (send, close, respawn) happens on one worker thread, so End call and
rotation can never race a send. Claude problems pause guidance; they never stop capture.
"""
from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field, replace

from oncall_copilot.brain.claude_cli import CallResult, LiveSession
from oncall_copilot.brain.gates import TurnGate
from oncall_copilot.brain.health import HealthStatus, Level
from oncall_copilot.brain.prompts import build_deep_line, build_seed_message, build_turn_message
from oncall_copilot.brain.schemas import DeepReply, LiveReply, NextAction, parse_live_reply
from oncall_copilot.config import Settings
from oncall_copilot.kb.base import KnowledgeSource, SentTracker, Snippet
from oncall_copilot.session.models import CaseState, Segment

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
    ) -> None:
        self._factory, self._gate, self._kb, self.state, self._s = session_factory, gate, kb, state, s
        self._on_update, self._on_status = on_update, on_status
        self._on_needs_deeper, self._on_result = on_needs_deeper, on_result
        self._auth_check = auth_check
        self._state_lock = state_lock if state_lock is not None else threading.RLock()
        self._sent = SentTracker()
        self._lock = threading.Lock()
        self._pending: list[Segment] = []   # not yet sent to Claude
        self._history: list[Segment] = []   # already sent
        self._recent_client: list[str] = []
        self._deep_note = ""                # one [DEEP] line for the next turn
        self._ticket = ""                   # for the rotation seed
        self._inflight = False
        self._forced = False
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
        return bool(self._submit(lambda: self._begin(ticket_context, gen)).result())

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
        if self._ended or self.paused or self._inflight:
            return
        with self._lock:
            has_new = bool(self._pending)
        if self._forced or (has_new and self._gate.ready(now, engineer_speaking, client_speaking)):
            forced, self._forced = self._forced, False
            self._inflight = True
            self._gate.mark_fired(now)
            gen = self.generation
            self._jobs.put(lambda: self._turn_job(forced, gen))

    def help_now(self) -> None:
        """Engineer pressed Help me: the next tick fires regardless of the gates."""
        if self._ended or self.paused:
            return
        self._forced = True
        self._gate.force()

    def recheck(self) -> bool:
        """While paused: auth check plus a respawn. True means guidance resumed."""
        if self._ended:
            return False
        if not self.paused:
            return True
        gen = self.generation
        return bool(self._submit(lambda: self._recheck(gen)).result())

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
        res = self._send(sess, msg)
        if gen != self.generation:
            return False
        if not res.ok:
            self._pause()
            return False
        return True

    def _turn_job(self, forced: bool, gen: int) -> None:
        try:
            if gen != self.generation:
                return
            seed = self._seed()  # history before this turn's new lines
            with self._lock:
                new, self._pending = self._pending, []
                deep, self._deep_note = self._deep_note, ""
            sess, fresh = self._session, False
            if sess is None or not sess.alive or sess.turns >= self._s.gates.rotation_turns:
                sess, fresh = self._new_session(), True  # rotation (or dead session)
            # snippets are chosen after any rotation: the sent-tracker is per session
            body = self._body(new, self._kb_snippets(), forced, deep)
            with self._lock:
                self._history.extend(new)
                del self._history[:-50]
            msg = seed + "\n" + body if fresh else body
            res = self._send(sess, msg)
            if not res.ok and gen == self.generation:
                if sess.alive:
                    res = self._send(sess, msg)  # retry once on the same session
                if not res.ok and gen == self.generation:
                    sess = self._new_session()   # respawn with the seed
                    res = self._send(sess, seed + "\n" + body)
            if gen != self.generation:
                return  # End call pressed mid-turn: drop the late result
            if not res.ok:
                self._pause()
                return
            self._handle_reply(res.text or "")
        finally:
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
                call_type=reply.type, facts=list(reply.facts),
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
        res = self._send(sess, self._seed())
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
    def _body(new: list[Segment], snips: list[Snippet], forced: bool, deep: str = "") -> str:
        segs = [replace(sg, text=sg.text[:_LINE_MAX]) for sg in new]
        body = build_turn_message(segs, snips, forced=forced, deep=deep)
        while len(body) > _BODY_MAX and len(segs) > 1:
            segs.pop(0)  # drop oldest lines first
            body = build_turn_message(segs, snips, forced=forced, deep=deep)
        return body[:_BODY_MAX]
