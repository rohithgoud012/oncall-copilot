"""Per-call usage log (JSONL) and per-purpose summary report."""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .claude_cli import CallResult


class UsageLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(self, purpose: str, model: str, r: "CallResult", attempt: int) -> None:
        u = r.usage
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "purpose": purpose, "model": model,
               "attempt": attempt, "ok": r.ok, "error_kind": r.error_kind,
               "input": u.input_tokens, "output": u.output_tokens, "thinking": u.thinking_tokens,
               "cache_read": u.cache_read, "cache_creation": u.cache_creation, "wall_ms": u.wall_ms}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError:
            pass  # observability must never break a call


@dataclass
class PurposeStats:
    calls: int = 0
    failures: int = 0
    input: int = 0
    output: int = 0
    thinking: int = 0
    cache_read: int = 0
    cache_creation: int = 0
    cache_hit_pct: float = 0.0
    output_p50: float = 0.0
    output_p90: float = 0.0
    wall_p50: float = 0.0
    wall_p90: float = 0.0


def _pct(vals: list[float], q: float) -> float:
    vals = sorted(vals)
    return float(vals[min(len(vals) - 1, int(round(q * (len(vals) - 1))))]) if vals else 0.0


def summarize(path: Path) -> dict[str, PurposeStats]:
    path = Path(path)
    if not path.exists():
        return {}
    by: dict[str, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        by.setdefault(row.get("purpose", "other"), []).append(row)
    out: dict[str, PurposeStats] = {}
    for purpose, rows in by.items():
        s = PurposeStats(calls=len(rows), failures=sum(1 for r in rows if not r.get("ok")))
        for key in ("input", "output", "thinking", "cache_read", "cache_creation"):
            setattr(s, key, sum(r.get(key, 0) for r in rows))
        denom = s.input + s.cache_read + s.cache_creation
        s.cache_hit_pct = 100 * s.cache_read / denom if denom else 0.0
        outs = [r.get("output", 0) for r in rows if r.get("ok")]
        walls = [r.get("wall_ms", 0) for r in rows]
        s.output_p50, s.output_p90 = _pct(outs, .5), _pct(outs, .9)
        s.wall_p50, s.wall_p90 = _pct(walls, .5), _pct(walls, .9)
        out[purpose] = s
    return out


def format_report(stats: dict[str, PurposeStats]) -> str:
    head = (f"{'purpose':<14}{'calls':>6}{'fail':>6}{'in':>9}{'out':>9}{'think':>9}{'cache_rd':>10}"
            f"{'cache_wr':>10}{'hit%':>6}{'out p50':>9}{'out p90':>9}{'wall p50':>10}{'wall p90':>10}")
    lines = [head, "-" * len(head)]
    for purpose, s in sorted(stats.items()):
        lines.append(f"{purpose:<14}{s.calls:>6}{s.failures:>6}{s.input:>9,}{s.output:>9,}{s.thinking:>9,}"
                     f"{s.cache_read:>10,}{s.cache_creation:>10,}{s.cache_hit_pct:>5.0f}%"
                     f"{s.output_p50:>9,.0f}{s.output_p90:>9,.0f}"
                     f"{s.wall_p50:>8,.0f}ms{s.wall_p90:>8,.0f}ms")
    return "\n".join(lines)
