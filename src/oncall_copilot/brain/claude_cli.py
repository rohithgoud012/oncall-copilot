"""The only way the app talks to Claude: the `claude -p` CLI on the engineer's subscription login."""
from __future__ import annotations

import json
import os
import re
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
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

# Error-text sentinels for a CLI that cannot be run (health.py matches these exactly).
CLI_MISSING = "Claude CLI not found"
CLI_SHIM = "Claude CLI found as an npm shim"
_SHIM_SUFFIXES = (".cmd", ".bat")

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

    def executable(self) -> str | None:
        """Full path of the CLI binary. Popen does not apply PATHEXT, shutil.which does."""
        return shutil.which(self.cli[0])

    def is_npm_shim(self) -> bool:
        """A `claude.cmd`/`.bat` shim (npm install). It is never run: going through cmd.exe
        would mangle the `""` and MCP-JSON arguments. The native claude.exe is required."""
        exe = self.executable()
        return exe is not None and Path(exe).suffix.lower() in _SHIM_SUFFIXES

    def command(self) -> list[str]:
        """The configured command with its first element resolved (list form, no shell)."""
        return [self.executable() or self.cli[0], *self.cli[1:]]

    def unrunnable_error(self) -> str | None:
        """Error text when the CLI cannot be launched safely, else None."""
        if self.is_npm_shim():
            return f"{CLI_SHIM}: {self.executable()!r}"
        return None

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

    def base_args(self, model: str, effort: str | None, system_file: Path,
                  stream: bool = False) -> list[str]:
        fmt = (["--input-format", "stream-json", "--output-format", "stream-json", "--verbose"]
               if stream else ["--output-format", "json"])
        args = [*self.command(), "-p", *fmt, "--model", model, *ISOLATION_FLAGS,
                "--system-prompt-file", str(system_file)]
        if effort:
            args += ["--effort", effort]
        return args

    def _popen_kwargs(self) -> dict:
        kw: dict = {"cwd": self.neutral_cwd(), "env": self.child_env(),
                    "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}  # binary pipes: no CRLF/cp1252
        if sys.platform != "win32":
            kw["start_new_session"] = True  # own process group for killpg
        return kw

    @staticmethod
    def write_system_file(system: str) -> str:
        # newline="": no \n -> \r\n translation on Windows (prompt must be byte-identical).
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8",
                                         newline="") as f:
            f.write(system)
            return f.name

    def _attempt(self, prompt: str, system: str, stage: StageCfg) -> CallResult:
        t0 = time.monotonic()

        def wall() -> int:
            return int((time.monotonic() - t0) * 1000)

        bad = self.unrunnable_error()
        if bad:
            return CallResult(False, None, "other", bad, Usage(wall_ms=wall()))
        tmp_sys = None
        try:
            tmp_sys = self.write_system_file(system)
            cmd = self.base_args(stage.model, stage.effort, Path(tmp_sys))
            try:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, **self._popen_kwargs())
            except FileNotFoundError:
                return CallResult(False, None, "other", f"{CLI_MISSING}: {self.cli[0]!r}",
                                  Usage(wall_ms=wall()))
            try:
                out, err = proc.communicate(prompt.encode("utf-8"), timeout=stage.timeout_s)
            except subprocess.TimeoutExpired:
                kill_tree(proc)
                try:
                    proc.communicate(timeout=10)
                except Exception:
                    pass
                return CallResult(False, None, "timeout", f"timed out after {stage.timeout_s}s",
                                  Usage(wall_ms=wall()))
            return self._interpret((out or b"").decode("utf-8", "replace"),
                                   (err or b"").decode("utf-8", "replace"), proc.returncode, wall())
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
        return ClaudeCli.result_from_envelope(env, err, rc, wall_ms)

    @staticmethod
    def result_from_envelope(env: dict, err: str, rc: int, wall_ms: int) -> CallResult:
        """Shared by the one-shot json envelope and each stream-json `result` event."""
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
            if (r.ok or r.error_kind in ("auth", "limit")
                    or (r.error_text or "").startswith((CLI_MISSING, CLI_SHIM))):
                break
        return r

    def _run_quick(self, *args: str) -> str | None:
        if self.unrunnable_error():
            return None
        try:
            p = subprocess.run([*self.command(), *args], capture_output=True, encoding="utf-8",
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


class LiveSession:
    """One long-lived `claude -p` stream-json process per call (~0.8 s/turn vs ~3 s one-shot)."""

    def __init__(self, cli: ClaudeCli, *, system: str, stage: StageCfg, purpose: str = "live"):
        self.cli, self.system, self.stage, self.purpose = cli, system, stage, purpose
        self.turns = 0
        self._proc: subprocess.Popen | None = None
        self._results: queue.Queue = queue.Queue()  # result dicts; None = stdout closed
        self._stderr: list[str] = []
        self._sys_file: str | None = None
        self._eof = False
        self._closed = False

    @property
    def alive(self) -> bool:
        return self._proc is not None and not self._eof and self._proc.poll() is None

    def start(self) -> None:
        if self._proc is not None or self._closed:
            return
        bad = self.cli.unrunnable_error()
        if bad:
            self._eof = True
            self._stderr.append(bad)
            return
        self._sys_file = self.cli.write_system_file(self.system)
        cmd = self.cli.base_args(self.stage.model, self.stage.effort, Path(self._sys_file), stream=True)
        try:
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, **self.cli._popen_kwargs())
        except FileNotFoundError:
            self._cleanup_file()
            self._eof = True
            self._stderr.append(f"{CLI_MISSING}: {self.cli.cli[0]!r}")
            return
        threading.Thread(target=self._read_stdout, args=(self._proc,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(self._proc,), daemon=True).start()

    def _read_stdout(self, proc: subprocess.Popen) -> None:
        try:
            for raw in proc.stdout:
                try:
                    ev = json.loads(raw.decode("utf-8", "replace"))
                except json.JSONDecodeError:
                    continue
                if isinstance(ev, dict) and ev.get("type") == "result":
                    self._results.put(ev)
        except (OSError, ValueError):
            pass
        finally:
            self._results.put(None)

    def _read_stderr(self, proc: subprocess.Popen) -> None:
        try:
            for raw in proc.stderr:
                self._stderr.append(raw.decode("utf-8", "replace"))
                del self._stderr[:-20]
        except (OSError, ValueError):
            pass

    def _fail(self, kind: ErrorKind, msg: str, t0: float) -> CallResult:
        return CallResult(False, None, kind, msg, Usage(wall_ms=int((time.monotonic() - t0) * 1000)))

    def _dead_result(self, t0: float) -> CallResult:
        msg = "".join(self._stderr).strip()[-500:] or "Claude process exited"
        return self._fail(classify_error(msg), msg, t0)

    def _finish(self, r: CallResult) -> CallResult:
        self.cli.log.record(self.purpose, self.stage.model, r, 1)
        return r

    def send(self, text: str) -> CallResult:
        t0 = time.monotonic()
        if self._proc is None:
            self.start()
        if not self.alive:
            return self._finish(self._dead_result(t0))
        line = json.dumps({"type": "user", "message": {"role": "user", "content": text}},
                          ensure_ascii=False) + "\n"
        try:
            self._proc.stdin.write(line.encode("utf-8"))
            self._proc.stdin.flush()
        except (OSError, ValueError):
            self._eof = True
            return self._finish(self._dead_result(t0))
        try:
            ev = self._results.get(timeout=self.stage.timeout_s)
        except queue.Empty:
            self.close()  # a late result would pollute the next turn
            return self._finish(self._fail("timeout", f"timed out after {self.stage.timeout_s}s", t0))
        if ev is None:
            self._eof = True
            return self._finish(self._dead_result(t0))
        self.turns += 1
        return self._finish(ClaudeCli.result_from_envelope(
            ev, "", 0, int((time.monotonic() - t0) * 1000)))

    def _cleanup_file(self) -> None:
        if self._sys_file:
            try:
                os.unlink(self._sys_file)
            except OSError:
                pass
            self._sys_file = None

    def close(self) -> None:
        proc, self._proc = self._proc, None
        self._eof = self._closed = True
        if proc is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
            kill_tree(proc)
            try:
                proc.wait(timeout=10)
            except Exception:
                pass
        self._cleanup_file()
