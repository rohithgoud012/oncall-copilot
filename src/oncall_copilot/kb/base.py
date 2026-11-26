"""Knowledge-base types."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Snippet:
    id: str
    doc: str
    section: str
    text: str
    score: float
