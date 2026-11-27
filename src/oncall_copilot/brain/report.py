"""End-of-call report: one Sonnet call over the compacted transcript and final case state.

`ReportGenerator.generate` makes exactly one call and returns None on any failure. The
orchestration helpers save the result, or queue the call as pending for `retry_pending`.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from oncall_copilot.brain.claude_cli import ClaudeCli
from oncall_copilot.brain.schemas import Report, RootCause, parse_model
from oncall_copilot.config import Settings
from oncall_copilot.session.models import OPEN_QUESTIONS_MAX, CallSession, CaseState, Segment
from oncall_copilot.session.store import CallStore

# Whole words only, so "likely", "umbrella" and "unhappy" survive.
_FILLERS = re.compile(r"(?<!\w)(?:um|uh|er|ah|like|you know|i mean)(?!\w)", re.IGNORECASE)


def _clean(text: str) -> str:
    t = _FILLERS.sub(" ", text)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^[\s,]+", "", t)            # stray leading commas left by removed fillers
    t = re.sub(r",(?:\s*,)+", ",", t)        # ", ," -> ","
    t = re.sub(r"\s+([,.?!])", r"\1", t)     # no space before punctuation
    t = re.sub(r",(?=[.?!]|$)", "", t)       # comma right before terminal punctuation
    return t.strip()


def compact_transcript(segs: Sequence[Segment]) -> str:
    """Merge consecutive same-speaker segments into `C: ...` / `E: ...` lines, minus fillers."""
    merged: list[tuple[str, list[str]]] = []
    for s in segs:
        if merged and merged[-1][0] == s.speaker:
            merged[-1][1].append(s.text)
        else:
            merged.append((s.speaker, [s.text]))
    lines = []
    for speaker, texts in merged:
        text = _clean(" ".join(texts))
        if text:
            lines.append(f"{'C' if speaker == 'client' else 'E'}: {text}")
    return "\n".join(lines)


def _state_text(state: CaseState) -> str:
    """Facts, steps, ruled-out causes, hypotheses and the newest open questions.

    Guidance history is excluded: `asked`, the deep analysis' suggested `next_steps`, and
    open questions beyond the newest OPEN_QUESTIONS_MAX (the state already caps them)."""
    parts = []
    if state.call_type:
        parts.append(f"type: {state.call_type}")
    for label, items in (("facts", state.facts), ("steps done", state.steps_done),
                         ("ruled out", state.ruled_out),
                         ("open questions", state.open_questions[-OPEN_QUESTIONS_MAX:])):
        if items:
            parts.append(f"{label}: " + "; ".join(items))
    hyp = [h.get("text", "") for h in state.hypotheses if h.get("text")]
    if hyp:
        parts.append("hypotheses: " + "; ".join(hyp))
    return "\n".join(parts)


def build_report_prompt(cs: CallSession) -> str:
    parts = []
    if cs.ticket_context:
        parts.append(f"Ticket context:\n{cs.ticket_context}")
    parts.append("Transcript:\n" + (compact_transcript(cs.segments) or "(empty)"))
    parts.append("Case state:\n" + (_state_text(cs.state) or "(empty)"))
    return "\n\n".join(parts)


class ReportGenerator:
    def __init__(self, cli: ClaudeCli, s: Settings, system: str):
        self._cli, self._s, self._system = cli, s, system

    def generate(self, cs: CallSession) -> Report | None:
        res = self._cli.one_shot(build_report_prompt(cs), system=self._system,
                                 stage=self._s.claude.stages["report"], purpose="report", retries=0)
        if not res.ok:
            return None
        return parse_model(res.text, Report)


def _bullets(items: Sequence[str]) -> list[str]:
    return [f"- {x}" for x in items] or ["_None._"]


def render_markdown(r: Report) -> str:
    out = [
        "# End-of-call report", "",
        "## Status", f"Status: {r.status} | Call type: {r.call_type}", "",
        "## Summary", r.summary, "",
        "## Issue (client's words)", r.issue_in_client_words, "",
        "## Timeline", *([f"{i}. {t}" for i, t in enumerate(r.timeline, 1)] or ["_None._"]), "",
        "## Root cause", f"{r.root_cause.status}: {r.root_cause.text}",
    ]
    if r.root_cause.evidence:
        out.append(f"Evidence: {r.root_cause.evidence}")
    out += ["", "## Next steps"]
    out += [f"- [ ] {s.text} (owner: {s.owner}, due: {s.due or 'unset'})" for s in r.next_steps] or ["_None._"]
    out += ["", "## Open questions", *_bullets(r.open_questions), "",
            "## Client email", r.client_email, "",
            "## Ticket note", r.ticket_note, "",
            "## Coaching", "### Went well", *_bullets(r.coaching.went_well), "",
            "### Try next", *_bullets(r.coaching.try_next), ""]
    return "\n".join(out)


EMPTY_CALL_SUMMARY = "No speech was captured on this call."


def save_empty_call_report(cs: CallSession, store: CallStore) -> Report:
    """A call with no transcript gets a stub report: no Claude call, no tokens."""
    r = Report(summary=EMPTY_CALL_SUMMARY, call_type=cs.state.call_type or "other",
               issue_in_client_words="", root_cause=RootCause(status="unknown", text=""),
               status="info_only", client_email="", ticket_note="")
    store.save_report(cs, render_markdown(r), r.model_dump())
    return r


def generate_and_save(gen: ReportGenerator, cs: CallSession, store: CallStore) -> Report | None:
    """Generate and persist the report. On failure the call stays pending for a later retry
    (at most MAX_REPORT_ATTEMPTS failures). An empty call gets the stub report."""
    if not cs.segments:
        return save_empty_call_report(cs, store)
    r = gen.generate(cs)
    if r is None:
        store.record_report_failure(cs.call_id)
        return None
    store.save_report(cs, render_markdown(r), r.model_dump())
    return r


def retry_pending(store: CallStore, gen: ReportGenerator) -> int:
    """Retry every pending report once. Returns how many succeeded."""
    done = 0
    for call_id in store.pending_reports():
        if generate_and_save(gen, store.load(call_id), store) is not None:
            done += 1
    return done
