"""Per-call data model: transcript segments and case state."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:  # avoid a session -> brain import cycle; duck-typed at runtime
    from oncall_copilot.brain.schemas import DeepReply, LiveReply

Speaker = Literal["client", "engineer"]
OPEN_QUESTIONS_MAX = 5  # newest suggested questions not yet asked (seed + report)
NEXT_STEPS_MAX = 3      # from the latest deep analysis
RULED_OUT_MAX = 8


@dataclass(frozen=True)
class Segment:
    speaker: Speaker
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Fact:
    text: str


class CaseState(BaseModel):
    call_type: str | None = None
    facts: list[str] = Field(default_factory=list)
    hypotheses: list[dict] = Field(default_factory=list)
    steps_done: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    asked: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)  # latest deep analysis only
    ruled_out: list[str] = Field(default_factory=list)

    @staticmethod
    def _norm(s: str) -> str:
        return " ".join(s.lower().split())

    def _add_unique(self, target: list[str], items) -> None:
        seen = {self._norm(x) for x in target}
        for it in items:
            k = self._norm(it)
            if k and k not in seen:
                seen.add(k)
                target.append(it.strip())

    def merge_live(self, r: "LiveReply") -> None:
        """Fold a live reply into the state (facts always; the rest only on chg)."""
        self._add_unique(self.facts, r.facts)
        if not r.chg:
            return
        if r.type:
            self.call_type = r.type
        asked = {self._norm(x) for x in self.asked}
        qs = ([r.next.text] if r.next and r.next.kind == "ask" else []) + list(r.alt)
        self._add_unique(self.open_questions, [q for q in qs if self._norm(q) not in asked])
        del self.open_questions[:-OPEN_QUESTIONS_MAX]  # bounded: not a guidance history

    def merge_deep(self, r: "DeepReply") -> None:
        """Replace hypotheses and next steps with the deep analysis; accumulate ruled-out
        causes in their own (capped) list, never as facts."""
        self.hypotheses = [h.model_dump() for h in r.hypotheses]
        self.next_steps = [x.strip() for x in r.next_steps if x.strip()][:NEXT_STEPS_MAX]
        self._add_unique(self.ruled_out, r.ruled_out)
        del self.ruled_out[:-RULED_OUT_MAX]

    def mark_asked(self, q: str) -> None:
        k = self._norm(q)
        if k not in {self._norm(x) for x in self.asked}:
            self.asked.append(q.strip())
        self.open_questions = [x for x in self.open_questions if self._norm(x) != k]


@dataclass
class CallSession:
    call_id: str
    started_at: datetime
    ticket_context: str = ""
    segments: list[Segment] = field(default_factory=list)
    state: CaseState = field(default_factory=CaseState)
    ended_at: datetime | None = None
