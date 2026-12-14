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
    '"tech":"<=220 chars, engineer-only tool/command and layer",'
    '"alt":["<=90 chars, max 2 other questions"],'
    '"type":"status_check|troubleshooting|escalation|difficult_client|other",'
    '"facts":["<=60 chars, max 5"],'
    '"needs_deeper":true|false}'
)
SEED_MAX = 1500
DEEP_LINE_MAX = 200
# Seed budgets in priority order (chars per section; the case part is capped at
# _SEED_STATE_MAX so the last transcript lines always get the rest).
_SEED_STATE_MAX = 1000
_SEED_SECTIONS = (("type", 40), ("hypotheses", 260), ("ticket", 300), ("facts (newest first)", 300),
                  ("next steps", 160), ("open questions", 200), ("ruled out", 120),
                  ("asked", 120), ("done", 100))


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def _profile_text(root: Path) -> str:
    profile = yaml.safe_load(_read(root / "config" / "engineer.yaml")) or {}
    return yaml.safe_dump(profile, sort_keys=True, allow_unicode=True).strip()


def build_live_system(root: Path) -> str:
    root = Path(root)
    profile_text = _profile_text(root)
    playbooks = "\n\n".join(_read(p) for p in sorted((root / "playbooks").glob("*.md"), key=lambda p: p.name))
    out = _read(root / "prompts" / "live_guidance.md")
    for key, val in (("{schema}", LIVE_SCHEMA), ("{engineer_profile}", profile_text), ("{playbooks}", playbooks)):
        out = out.replace(key, val)
    return out


def build_deep_system(root: Path) -> str:
    """Deep-analysis system prompt; the NOC stack playbook fills {stack} (empty if absent)."""
    root = Path(root)
    stack = root / "playbooks" / "noc_stack.md"
    return _read(root / "prompts" / "deep_troubleshoot.md").replace(
        "{stack}", _read(stack) if stack.exists() else "")


def build_report_system(root: Path) -> str:
    """System prompt for the end-of-call report: the engineer profile fills the email voice."""
    root = Path(root)
    return _read(root / "prompts" / "post_call_report.md").replace(
        "{engineer_profile}", _profile_text(root))


def _line(s: Segment) -> str:
    return f"{'C' if s.speaker == 'client' else 'E'}: {s.text}"


def _kb(snippets: Sequence[Snippet]) -> list[str]:
    return [f"[KB {s.id}] {s.text}" for s in snippets]


def build_turn_message(new: Sequence[Segment], snippets: Sequence[Snippet],
                       ticket_context: str = "", forced: bool = False, deep: str = "") -> str:
    lines: list[str] = []
    if ticket_context:
        lines.append(f"[TICKET] {ticket_context}")
    lines += [_line(s) for s in new]
    if deep:
        lines.append(deep)
    lines += _kb(snippets)
    if forced:
        lines.append("[HELP]")
    return "\n".join(lines)


def _hyp_texts(state: CaseState) -> list[str]:
    return [h.get("text", "") for h in state.hypotheses if h.get("text")]


def _state_text(state: CaseState) -> str:
    parts = []
    if state.call_type:
        parts.append(f"type: {state.call_type}")
    for label, items in (("facts", state.facts), ("done", state.steps_done),
                         ("open", state.open_questions), ("asked", state.asked),
                         ("ruled out", state.ruled_out), ("next steps", state.next_steps)):
        if items:
            parts.append(f"{label}: " + "; ".join(items))
    hyp = _hyp_texts(state)
    if hyp:
        parts.append("hypotheses: " + "; ".join(hyp))
    return "\n".join(parts)


def _fit(items: Sequence[str], budget: int) -> str:
    """Join whole items in the given order while they fit; a too-long first item is cut."""
    out = ""
    for it in items:
        it = " ".join(it.split())
        if not it:
            continue
        cand = f"{out}; {it}" if out else it
        if len(cand) > budget:
            if not out:
                out = it[:budget]
            break
        out = cand
    return out


def build_seed_message(state: CaseState, last: Sequence[Segment], ticket: str = "") -> str:
    """Compact restart seed for a rotated live session (<= 1500 chars).

    Each section has its own budget, in priority order: hypotheses, ticket, newest facts,
    the latest deep next steps, open questions, ruled-out causes, asked, done. The last
    transcript lines fill what is left."""
    content = {
        "type": [state.call_type or ""],
        "hypotheses": _hyp_texts(state),
        "ticket": [ticket],
        "facts (newest first)": list(reversed(state.facts)),
        "next steps": state.next_steps,
        "open questions": list(reversed(state.open_questions)),
        "ruled out": list(reversed(state.ruled_out)),
        "asked": list(reversed(state.asked)),
        "done": list(reversed(state.steps_done)),
    }
    head = "[RESUME] Call in progress. Case so far:"
    lines: list[str] = []
    used = 0
    for label, budget in _SEED_SECTIONS:
        text = _fit(content[label], budget)
        if not text:
            continue
        line = f"{label}: {text}"
        if used + len(line) + 1 > _SEED_STATE_MAX:
            continue  # a lower-priority section may still fit
        lines.append(line)
        used += len(line) + 1
    body = "\n".join([head, *lines])
    tail = [_line(s)[:200] for s in last][-6:]
    while tail and len(body) + 1 + len("\n".join(tail)) > SEED_MAX:
        tail.pop(0)
    msg = body + ("\n" + "\n".join(tail) if tail else "")
    return msg[:SEED_MAX]


def build_deep_line(hypotheses: Sequence[str], next_steps: Sequence[str]) -> str:
    """One compact line that tells the live session what the deep analysis found."""
    if not hypotheses and not next_steps:
        return ""
    parts = []
    if hypotheses:
        parts.append(f"likely: {hypotheses[0]}")
    if next_steps:
        parts.append(f"next: {next_steps[0]}")
    return ("[DEEP] " + "; ".join(parts))[:DEEP_LINE_MAX]


def build_deep_prompt(state: CaseState, last20: Sequence[Segment], snippets: Sequence[Snippet]) -> str:
    parts = ["Case state:\n" + (_state_text(state) or "(empty)"), "Last lines:"]
    parts += [_line(s) for s in last20[-20:]]
    parts += _kb(snippets)
    return "\n".join(parts)


__all__ = ["build_live_system", "build_report_system", "build_deep_system", "build_turn_message", "build_seed_message", "build_deep_prompt",
           "build_deep_line", "LIVE_SCHEMA"]
