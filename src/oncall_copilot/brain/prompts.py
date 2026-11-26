"""Prompt and message builders. The live system prompt is static (cache-friendly)."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import yaml

from oncall_copilot.kb.base import Snippet
from oncall_copilot.session.models import CaseState, Segment

LIVE_SCHEMA = (
    '{"chg":0|1,'
    '"say":"<=200 chars, exact script",'
    '"next":{"kind":"ask|do","text":"<=90 chars","src":"kb:<id>|general"},'
    '"cue":"<=60 chars",'
    '"alt":["<=90 chars, max 2 other questions"],'
    '"type":"status_check|troubleshooting|escalation|difficult_client|other",'
    '"facts":["<=60 chars, max 5"],'
    '"needs_deeper":true|false}'
)
SEED_MAX = 1500


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def build_live_system(root: Path) -> str:
    root = Path(root)
    profile = yaml.safe_load(_read(root / "config" / "engineer.yaml")) or {}
    profile_text = yaml.safe_dump(profile, sort_keys=True, allow_unicode=True).strip()
    playbooks = "\n\n".join(_read(p) for p in sorted((root / "playbooks").glob("*.md"), key=lambda p: p.name))
    out = _read(root / "prompts" / "live_guidance.md")
    for key, val in (("{schema}", LIVE_SCHEMA), ("{engineer_profile}", profile_text), ("{playbooks}", playbooks)):
        out = out.replace(key, val)
    return out


def _line(s: Segment) -> str:
    return f"{'C' if s.speaker == 'client' else 'E'}: {s.text}"


def _kb(snippets: Sequence[Snippet]) -> list[str]:
    return [f"[KB {s.id}] {s.text}" for s in snippets]


def build_turn_message(new: Sequence[Segment], snippets: Sequence[Snippet],
                       ticket_context: str = "", forced: bool = False) -> str:
    lines: list[str] = []
    if ticket_context:
        lines.append(f"[TICKET] {ticket_context}")
    lines += [_line(s) for s in new]
    lines += _kb(snippets)
    if forced:
        lines.append("[HELP]")
    return "\n".join(lines)


def _state_text(state: CaseState) -> str:
    parts = []
    if state.call_type:
        parts.append(f"type: {state.call_type}")
    for label, items in (("facts", state.facts), ("done", state.steps_done),
                         ("open", state.open_questions), ("asked", state.asked)):
        if items:
            parts.append(f"{label}: " + "; ".join(items))
    hyp = [h.get("text", "") for h in state.hypotheses if h.get("text")]
    if hyp:
        parts.append("hypotheses: " + "; ".join(hyp))
    return "\n".join(parts)


def build_seed_message(state: CaseState, last: Sequence[Segment]) -> str:
    """Compact restart seed for a rotated live session (<= 1500 chars)."""
    head = "[RESUME] Call in progress. Case so far:\n"
    state_text = _state_text(state)[:800]
    tail = [_line(s)[:200] for s in last][-6:]
    while tail and len(head) + len(state_text) + 1 + len("\n".join(tail)) > SEED_MAX:
        tail.pop(0)
    msg = head + state_text + ("\n" + "\n".join(tail) if tail else "")
    return msg[:SEED_MAX]


def build_deep_prompt(state: CaseState, last20: Sequence[Segment], snippets: Sequence[Snippet]) -> str:
    parts = ["Case state:\n" + (_state_text(state) or "(empty)"), "Last lines:"]
    parts += [_line(s) for s in last20[-20:]]
    parts += _kb(snippets)
    return "\n".join(parts)


def load_prompt(root: Path, name: str) -> str:
    """Read ``prompts/<name>.md`` (deep_troubleshoot / post_call_report) verbatim."""
    return _read(Path(root) / "prompts" / f"{name}.md")


def build_report_system(root: Path) -> str:
    profile = yaml.safe_load(_read(Path(root) / "config" / "engineer.yaml")) or {}
    text = yaml.safe_dump(profile, sort_keys=True, allow_unicode=True).strip()
    return load_prompt(root, "post_call_report").replace("{engineer_profile}", text)


def build_report_prompt(state: CaseState, transcript: Sequence[Segment]) -> str:
    """Compacted transcript: same-speaker runs merged into one line."""
    merged: list[tuple[str, str]] = []
    for s in transcript:
        if merged and merged[-1][0] == s.speaker:
            merged[-1] = (s.speaker, merged[-1][1] + " " + s.text)
        else:
            merged.append((s.speaker, s.text))
    lines = [_line(Segment(sp, 0, 0, t)) for sp, t in merged]
    return "Case state:\n" + (_state_text(state) or "(empty)") + "\nTranscript:\n" + "\n".join(lines)


__all__ = ["build_live_system", "build_turn_message", "build_seed_message", "build_deep_prompt",
           "build_report_system", "build_report_prompt", "load_prompt", "LIVE_SCHEMA"]
