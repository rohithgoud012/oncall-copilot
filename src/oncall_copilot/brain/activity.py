"""Claude activity events: one `start` and one `end` per call, for the dashboard."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from oncall_copilot.brain.claude_cli import Usage

ActivityKind = Literal["connect", "answer", "deep"]
STILL_SPEAKING = " (still speaking)"


@dataclass(frozen=True)
class ClaudeActivity:
    kind: ActivityKind
    phase: Literal["start", "end"]
    model: str                  # stage model string, e.g. "haiku"
    sent: str = ""              # start: exact text sent (answer/deep); "" for connect
    ok: bool = True             # end only
    usage: Usage | None = None  # end only
