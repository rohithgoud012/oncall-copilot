"""On-demand deep troubleshooting: one background Sonnet call, rate-limited by a cooldown.

The analyzer never touches CaseState. It snapshots the state, runs the call on a daemon
thread, and hands the parsed DeepReply to `on_done`; the app decides how to merge it.
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Sequence

from oncall_copilot.brain.activity import ClaudeActivity
from oncall_copilot.brain.claude_cli import CallResult, ClaudeCli
from oncall_copilot.brain.prompts import build_deep_prompt
from oncall_copilot.brain.schemas import DeepReply, parse_model
from oncall_copilot.config import Settings
from oncall_copilot.kb.base import Snippet
from oncall_copilot.session.models import CaseState, Segment


class DeepAnalyzer:
    def __init__(self, cli: ClaudeCli, s: Settings, system: str,
                 on_done: Callable[[DeepReply], None],
                 on_activity: Callable[[ClaudeActivity], None] = lambda a: None) -> None:
        self._cli, self._s, self._system, self._on_done = cli, s, system, on_done
        self._on_activity = on_activity
        self._lock = threading.Lock()
        self._gen = 0                     # bumped by cancel(); stale results are dropped
        self._running = False
        self._last_accepted: float | None = None
        self._thread: threading.Thread | None = None

    def request(self, state: CaseState, last20: Sequence[Segment],
                snippets: Sequence[Snippet], now: float) -> bool:
        """Start a deep analysis. False when on cooldown or one is already running."""
        cooldown = self._s.gates.deep_cooldown_s
        with self._lock:
            if self._running:
                return False
            if self._last_accepted is not None and now - self._last_accepted < cooldown:
                return False
            self._last_accepted = now
            self._running = True
            gen = self._gen
            # Snapshot now: the caller's state keeps changing while the call is in flight.
            snap_state = state.model_copy(deep=True)
            snap_last = list(last20)
            snap_snips = list(snippets)
            self._thread = threading.Thread(
                target=self._run, args=(gen, snap_state, snap_last, snap_snips),
                name="deep-analyzer", daemon=True)
            self._thread.start()
        return True

    def cancel(self) -> None:
        """Drop any in-flight result. A later request is allowed again (subject to cooldown)."""
        with self._lock:
            self._gen += 1
            self._running = False

    def wait(self, timeout: float = 5.0) -> bool:
        """Block until the most recent background call has finished (tests and shutdown)."""
        t = self._thread
        if t is None:
            return True
        t.join(timeout)
        return not t.is_alive()

    def _emit(self, act: ClaudeActivity) -> None:
        try:
            self._on_activity(act)
        except Exception:  # noqa: BLE001 - a callback must not break the call
            pass

    def _run(self, gen: int, state: CaseState, last20: list[Segment],
             snippets: list[Snippet]) -> None:
        reply: DeepReply | None = None
        try:
            prompt = build_deep_prompt(state, last20, snippets)
            stage = self._s.claude.stages["deep"]
            self._emit(ClaudeActivity("deep", "start", stage.model, sent=prompt))
            res = CallResult(False, None, "other", "call failed")
            try:
                res = self._cli.one_shot(prompt, system=self._system, stage=stage, purpose="deep")
            finally:  # exactly one end per start, even when the call raises or the result is dropped
                self._emit(ClaudeActivity("deep", "end", stage.model, ok=res.ok, usage=res.usage))
            if res.ok:
                reply = parse_model(res.text, DeepReply)
        finally:
            with self._lock:
                current = gen == self._gen
                if current:
                    self._running = False
            if current and reply is not None:
                self._on_done(reply)
