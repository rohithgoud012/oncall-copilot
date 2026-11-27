"""Echo filter: drop mic text that merely repeats the client's voice from speakers."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Sequence

from oncall_copilot.session.models import Segment

_PUNCT = re.compile(r"[^\w\s]")
OVERLAP_S = 0.5
CONTAIN_MIN_WORDS = 3  # shorter mic text ("okay") is judged on the whole-string ratio only


def _norm(text: str) -> str:
    return " ".join(_PUNCT.sub("", text.lower()).split())


def similarity(mic_text: str, client_text: str) -> float:
    """Whole-string ratio, or for 3+ word mic text the share of it found in the client
    text: an echo is often only part of the client's sentence."""
    a, b = _norm(mic_text), _norm(client_text)
    if not a or not b:
        return 0.0
    m = SequenceMatcher(None, a, b, autojunk=False)
    score = m.ratio()
    if len(a.split()) >= CONTAIN_MIN_WORDS:
        score = max(score, sum(blk.size for blk in m.get_matching_blocks()) / len(a))
    return score


def is_echo(
    mic: Segment,
    client_recent: Sequence[Segment],
    overlap_s: float = OVERLAP_S,
    threshold: float = 0.8,
) -> bool:
    for c in client_recent:
        if mic.start < c.end + overlap_s and mic.end > c.start - overlap_s:
            if similarity(mic.text, c.text) >= threshold:
                return True
    return False
