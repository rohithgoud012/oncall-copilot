"""Claude connectivity health: startup checks and zero-token idle checks."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from ..config import Settings
from .claude_cli import CLI_MISSING, CLI_SHIM, CallResult, ClaudeCli


class Level(Enum):
    GREEN = "green"
    AMBER = "amber"
    RED = "red"


@dataclass(frozen=True)
class HealthStatus:
    level: Level
    message: str
    fix: str | None = None


_MISSING = HealthStatus(Level.RED, CLI_MISSING,
                        "Install Claude Code, then run `claude auth login`")
_SHIM = HealthStatus(Level.RED, CLI_SHIM, "Install the native Claude Code build (claude.exe)")
_LOGGED_OUT = HealthStatus(Level.RED, "Not signed in to Claude", "Run `claude auth login`")
_NOT_SUBSCRIPTION = HealthStatus(Level.RED, "Claude is not using a subscription login",
                                 "Run `claude auth login` with your Claude account")
_LIMIT = HealthStatus(Level.RED, "Subscription limit reached", "Wait for your limit to reset")
_NETWORK = HealthStatus(Level.RED, "No network", "Check your connection")
_SLOW = HealthStatus(Level.AMBER, "Claude is slow", None)
_OK = HealthStatus(Level.GREEN, "Connected", None)


def status_from_result(r: CallResult, slow_ms: int = 4000, retried: bool = False) -> HealthStatus:
    if r.ok:
        return _SLOW if (retried or r.usage.wall_ms > slow_ms) else _OK
    err = r.error_text or ""
    if err.startswith(CLI_SHIM):
        return _SHIM
    if err.startswith(CLI_MISSING):
        return _MISSING
    if r.error_kind == "limit":
        return _LIMIT
    if r.error_kind == "auth":
        return _LOGGED_OUT
    if r.error_kind == "network":
        return _NETWORK
    return HealthStatus(Level.RED, "Claude is not responding", "Try again in a moment")


def check_auth_only(cli: ClaudeCli) -> HealthStatus:
    """Zero-token check: `claude auth status` never calls the model."""
    if cli.is_npm_shim():
        return _SHIM
    if cli.version() is None:
        return _MISSING
    st = cli.auth_status()
    if not st or not st.get("loggedIn"):
        return _LOGGED_OUT
    if st.get("authMethod") != "claude.ai":
        return _NOT_SUBSCRIPTION
    return _OK


def check_startup(cli: ClaudeCli, s: Settings) -> HealthStatus:
    """Version, then auth, then a one-token ping; stops at the first failure."""
    auth = check_auth_only(cli)
    if auth.level is not Level.GREEN:
        return auth
    r = cli.one_shot("Reply with exactly: OK", system="Reply tersely.",
                     stage=s.claude.stages["ping"], purpose="ping", retries=0)
    return status_from_result(r)


class HealthMonitor:
    def __init__(self, cli: ClaudeCli, s: Settings, on_change: Callable[[HealthStatus], None],
                 interval_s: float | None = None):
        self.cli, self.s, self.on_change = cli, s, on_change
        self.interval_s = s.timers.idle_auth_check_s if interval_s is None else interval_s
        self._last: HealthStatus | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _publish(self, st: HealthStatus) -> None:
        with self._lock:
            if self._last is not None and (self._last.level, self._last.message) == (st.level, st.message):
                return
            self._last = st
        self.on_change(st)

    def start_idle(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._publish(check_auth_only(self.cli))

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=5)
        self._thread = None

    def report(self, result: CallResult) -> None:
        """Feed a real call's result in so status tracks actual traffic."""
        self._publish(status_from_result(result))
