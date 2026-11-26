"""Knowledge-base types."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Snippet:
    id: str
    doc: str
    section: str
    text: str
    score: float


class KnowledgeSource(Protocol):
    def search(self, query: str, k: int = 3) -> list[Snippet]: ...


class SentTracker:
    """Remembers which snippet ids were already sent in this call."""

    def __init__(self) -> None:
        self._sent: set[str] = set()

    def filter_new(self, snips: list[Snippet]) -> list[Snippet]:
        fresh: list[Snippet] = []
        for snip in snips:
            if snip.id not in self._sent:
                self._sent.add(snip.id)
                fresh.append(snip)
        return fresh

    def reset(self) -> None:
        self._sent.clear()
