"""The only way the app talks to Claude: the `claude -p` CLI on the engineer's subscription login."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Sequence

from ..config import StageCfg
from .usage import UsageLog

ErrorKind = Literal["auth", "limit", "network", "timeout", "parse", "other"]

# `--tools ""` (not --disallowedTools): the latter still ships every tool schema in context.
# Never `--bare`.
ISOLATION_FLAGS = (
    "--tools", "",
    "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
    "--setting-sources", "",
    "--disable-slash-commands",
    "--no-session-persistence",
)

_LIMIT = re.compile(r"usage limit|limit reached|rate limit|5-hour|weekly limit", re.I)
_AUTH = re.compile(r"not logged in|/login|authentication|401|oauth|invalid api key", re.I)
_NETWORK = re.compile(r"enotfound|econnrefused|etimedout|getaddrinfo|network", re.I)


def classify_error(text: str) -> ErrorKind:
    for pat, kind in ((_LIMIT, "limit"), (_AUTH, "auth"), (_NETWORK, "network")):
        if pat.search(text or ""):
            return kind  # type: ignore[return-value]
    return "other"


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cache_read: int = 0
    cache_creation: int = 0
    wall_ms: int = 0


@dataclass
class CallResult:
    ok: bool
    text: str | None
    error_kind: ErrorKind | None
    error_text: str | None
    usage: Usage = field(default_factory=Usage)


def kill_tree(proc: subprocess.Popen) -> None:
    """`claude` spawns a Node subtree; Popen.kill() alone leaves it orphaned."""
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            import signal
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _usage_from_envelope(env: dict, wall_ms: int) -> Usage:
    u = env.get("usage") or {}
    thinking = sum((v or {}).get("thinkingTokens") or 0
                   for v in (env.get("modelUsage") or {}).values() if isinstance(v, dict))
    return Usage(input_tokens=u.get("input_tokens") or 0, output_tokens=u.get("output_tokens") or 0,
                 thinking_tokens=thinking, cache_read=u.get("cache_read_input_tokens") or 0,
                 cache_creation=u.get("cache_creation_input_tokens") or 0, wall_ms=wall_ms)


class ClaudeCli:
    def __init__(self, cli: Sequence[str], log: UsageLog, cwd: Path | None = None):
        self.cli = list(cli)
        self.log = log
        self.cwd = cwd

    def child_env(self) -> dict[str, str]:
        env = os.environ.copy()
        for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
            env.pop(k, None)  # a set key silently wins over the subscription login
        return env

    def neutral_cwd(self) -> str:
        """The caller's cwd leaks project context into the call; run from an empty temp dir."""
        d = Path(self.cwd) if self.cwd else Path(tempfile.gettempdir()) / "oncall_copilot_cwd"
        d.mkdir(parents=True, exist_ok=True)
        return str(d)

    def base_args(self, model: str, effort: str | None, system_file: Path) -> list[str]:
        args = [*self.cli, "-p", "--output-format", "json", "--model", model, *ISOLATION_FLAGS,
                "--system-prompt-file", str(system_file)]
        if effort:
            args += ["--effort", effort]
        return args

    def _popen_kwargs(self) -> dict:
        kw: dict = {"cwd": self.neutral_cwd(), "env": self.child_env(), "encoding": "utf-8",
                    "errors": "replace", "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
        if sys.platform != "win32":
            kw["start_new_session"] = True  # own process group for killpg
        return kw

    def _attempt(self, prompt: str, system: str, stage: StageCfg) -> CallResult:
        t0 = time.monotonic()

        def wall() -> int:
            return int((time.monotonic() - t0) * 1000)

        tmp_sys = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
                f.write(system)
                tmp_sys = f.name
            cmd = self.base_args(stage.model, stage.effort, Path(tmp_sys))
            try:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, **self._popen_kwargs())
            except FileNotFoundError:
                return CallResult(False, None, "other", f"Claude CLI not found: {self.cli[0]!r}",
                                  Usage(wall_ms=wall()))
            try:
                out, err = proc.communicate(prompt, timeout=stage.timeout_s)
            except subprocess.TimeoutExpired:
                kill_tree(proc)
                try:
                    proc.communicate(timeout=10)
                except Exception:
                    pass
                return CallResult(False, None, "timeout", f"timed out after {stage.timeout_s}s",
                                  Usage(wall_ms=wall()))
            return self._interpret(out or "", err or "", proc.returncode, wall())
        finally:
            if tmp_sys:
                try:
                    os.unlink(tmp_sys)
                except OSError:
                    pass

    @staticmethod
    def _interpret(out: str, err: str, rc: int, wall_ms: int) -> CallResult:
        try:
            env = json.loads(out)
        except json.JSONDecodeError:
            env = None
        if not isinstance(env, dict):
            if rc != 0:
                msg = (err or out).strip()[:500]
                return CallResult(False, None, classify_error(msg), msg, Usage(wall_ms=wall_ms))
            return CallResult(False, None, "parse", f"non-JSON output: {out[:200]!r}", Usage(wall_ms=wall_ms))
        usage = _usage_from_envelope(env, wall_ms)
        result = env.get("result")
        text = result if isinstance(result, str) else ""
        if env.get("is_error") or rc != 0:
            msg = (text or err).strip()[:500]
            return CallResult(False, None, classify_error(msg), msg, usage)
        if not text.strip():
            return CallResult(False, None, "parse", "empty result", usage)
        return CallResult(True, text, None, None, usage)

    def one_shot(self, prompt: str, *, system: str, stage: StageCfg, purpose: str,
                 retries: int = 1) -> CallResult:
        r = CallResult(False, None, "other", "no attempt made")
        for attempt in range(1, retries + 2):
            r = self._attempt(prompt, system, stage)
            self.log.record(purpose, stage.model, r, attempt)
            # auth/limit won't fix themselves on retry; a missing binary neither.
            if r.ok or r.error_kind in ("auth", "limit") or "not found" in (r.error_text or ""):
                break
        return r

    def _run_quick(self, *args: str) -> str | None:
        try:
            p = subprocess.run([*self.cli, *args], capture_output=True, encoding="utf-8",
                               errors="replace", timeout=20, cwd=self.neutral_cwd(),
                               env=self.child_env())
        except (OSError, subprocess.TimeoutExpired):
            return None
        return p.stdout  # logged-out `auth status` may exit non-zero yet still print JSON

    def version(self) -> str | None:
        out = self._run_quick("--version")
        return out.strip() or None if out is not None else None

    def auth_status(self) -> dict | None:
        out = self._run_quick("auth", "status", "--json")
        if out is None:
            return None
        try:
            d = json.loads(out)
        except json.JSONDecodeError:
            return None
        return d if isinstance(d, dict) else None
