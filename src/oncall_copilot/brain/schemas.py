"""Model reply schemas and tolerant parsing. Parsing never raises."""
from __future__ import annotations

import json
from typing import Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from oncall_copilot.brain.promises import strip_promises

T = TypeVar("T", bound=BaseModel)


def _cut(v: str, n: int) -> str:
    """At most n characters, never mid-word; "…" marks a cut."""
    if len(v) <= n:
        return v
    head = v[:n - 1]
    if not v[n - 1].isspace() and " " in head:
        head = head.rsplit(" ", 1)[0]
    return head.rstrip(" ,;:-") + "…"


# The prompts ask for shorter text than these limits: they only stop runaway replies,
# because the model often overshoots what it was asked by a few words.
def _clip(n: int):
    def f(v):
        return _cut(v, n) if isinstance(v, str) else v
    return f


def _clip_list(items: int, each: int):
    def f(v):
        if isinstance(v, list):
            return [_cut(x, each) if isinstance(x, str) else x for x in v[:items]]
        return v
    return f


class NextAction(BaseModel):
    kind: Literal["ask", "do"]
    text: str
    src: str = "general"

    _t = field_validator("text", mode="before")(_clip(180))
    _s = field_validator("src", mode="before")(_clip(60))


class LiveReply(BaseModel):
    chg: Literal[0, 1]
    say: str | None = None
    next: NextAction | None = None
    cue: str | None = None
    tech: str | None = None  # engineer-only technical step; never spoken to the client
    alt: list[str] = Field(default_factory=list)
    type: str | None = None
    facts: list[str] = Field(default_factory=list)
    needs_deeper: bool = False

    _say = field_validator("say", mode="before")(_clip(400))
    _cue = field_validator("cue", mode="before")(_clip(200))
    _tech = field_validator("tech", mode="before")(_clip(400))
    _type = field_validator("type", mode="before")(_clip(40))
    _alt = field_validator("alt", mode="before")(_clip_list(2, 180))
    _facts = field_validator("facts", mode="before")(_clip_list(5, 120))

    @model_validator(mode="after")
    def _no_promises(self):
        """say, alt and an "ask" are spoken to the client; "do" and cue are not."""
        if self.next is not None and self.next.kind == "ask":
            text = strip_promises(self.next.text)
            self.next = self.next.model_copy(update={"text": text}) if text else None
        self.alt = [a for a in (strip_promises(x) for x in self.alt) if a]
        if self.say is not None:
            ask = self.next.text if self.next is not None and self.next.kind == "ask" else None
            self.say = strip_promises(self.say) or ask
        return self


class Hypothesis(BaseModel):
    text: str
    likelihood: str = ""
    evidence: str = ""
    src: str = "general"

    _t = field_validator("text", "evidence", mode="before")(_clip(240))
    _l = field_validator("likelihood", "src", mode="before")(_clip(40))


class DeepReply(BaseModel):
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    ruled_out: list[str] = Field(default_factory=list)

    _h = field_validator("hypotheses", mode="before")(lambda v: v[:3] if isinstance(v, list) else v)
    _n = field_validator("next_steps", "ruled_out", mode="before")(_clip_list(5, 320))


class RootCause(BaseModel):
    status: Literal["confirmed", "suspected", "unknown"]
    text: str
    evidence: str = ""


class ReportStep(BaseModel):
    text: str
    owner: Literal["engineer", "client", "other_team"]
    due: str = ""


class Coaching(BaseModel):
    went_well: list[str] = Field(default_factory=list)
    try_next: list[str] = Field(default_factory=list)


class Report(BaseModel):
    summary: str
    call_type: str
    issue_in_client_words: str
    timeline: list[str] = Field(default_factory=list)
    root_cause: RootCause
    status: Literal["resolved", "in_progress", "escalated", "info_only"]
    next_steps: list[ReportStep] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    client_email: str
    ticket_note: str
    coaching: Coaching = Field(default_factory=Coaching)

    _email = field_validator("client_email")(strip_promises)


def _first_object(text: str):
    """Yield each balanced top-level ``{...}`` substring (string-aware)."""
    i = 0
    while True:
        start = text.find("{", i)
        if start < 0:
            return
        depth, in_str, esc = 0, False, False
        for j in range(start, len(text)):
            c = text[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    yield text[start:j + 1]
                    i = j + 1
                    break
        else:
            return  # unbalanced (truncated)


def parse_model(text: str | None, cls: type[T]) -> T | None:
    """Parse the first balanced JSON object in ``text``; None on any failure."""
    if not text or not isinstance(text, str):
        return None
    try:
        for chunk in _first_object(text):
            try:
                data = json.loads(chunk)
            except ValueError:
                continue
            if isinstance(data, dict):
                return cls.model_validate(data)
            return None
    except (ValidationError, ValueError, TypeError, RecursionError):
        return None
    return None


def parse_live_reply(text: str | None) -> LiveReply | None:
    return parse_model(text, LiveReply)
