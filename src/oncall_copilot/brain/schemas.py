"""Model reply schemas and tolerant parsing. Parsing never raises."""
from __future__ import annotations

import json
from typing import Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError, field_validator

T = TypeVar("T", bound=BaseModel)


def _clip(n: int):
    def f(v):
        return v[:n] if isinstance(v, str) else v
    return f


def _clip_list(items: int, each: int):
    def f(v):
        if isinstance(v, list):
            return [x[:each] if isinstance(x, str) else x for x in v[:items]]
        return v
    return f


class NextAction(BaseModel):
    kind: Literal["ask", "do"]
    text: str
    src: str = "general"

    _t = field_validator("text", mode="before")(_clip(90))
    _s = field_validator("src", mode="before")(_clip(60))


class LiveReply(BaseModel):
    chg: Literal[0, 1]
    say: str | None = None
    next: NextAction | None = None
    cue: str | None = None
    alt: list[str] = Field(default_factory=list)
    type: str | None = None
    facts: list[str] = Field(default_factory=list)
    needs_deeper: bool = False

    _say = field_validator("say", mode="before")(_clip(200))
    _cue = field_validator("cue", mode="before")(_clip(60))
    _type = field_validator("type", mode="before")(_clip(40))
    _alt = field_validator("alt", mode="before")(_clip_list(2, 90))
    _facts = field_validator("facts", mode="before")(_clip_list(5, 60))


class Hypothesis(BaseModel):
    text: str
    likelihood: str = ""
    evidence: str = ""
    src: str = "general"

    _t = field_validator("text", "evidence", mode="before")(_clip(120))
    _l = field_validator("likelihood", "src", mode="before")(_clip(40))


class DeepReply(BaseModel):
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    ruled_out: list[str] = Field(default_factory=list)

    _h = field_validator("hypotheses", mode="before")(lambda v: v[:3] if isinstance(v, list) else v)
    _n = field_validator("next_steps", "ruled_out", mode="before")(_clip_list(5, 160))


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
