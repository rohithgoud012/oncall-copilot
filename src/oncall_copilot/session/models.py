"""Per-call data model: transcript segments and case state."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Speaker = Literal["client", "engineer"]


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


@dataclass
class CallSession:
    call_id: str
    started_at: datetime
    ticket_context: str = ""
    segments: list[Segment] = field(default_factory=list)
    state: CaseState = field(default_factory=CaseState)
    ended_at: datetime | None = None
