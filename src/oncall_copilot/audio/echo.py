"""Echo filter: drop mic text that merely repeats the client's voice from speakers."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Sequence

from oncall_copilot.session.models import Segment

_PUNCT = re.compile(r"[^\w\s]")


def _norm(text: str) -> str:
    return " ".join(_PUNCT.sub("", text.lower()).split())


def is_echo(
    mic: Segment,
    client_recent: Sequence[Segment],
    overlap_s: float = 0.5,
    threshold: float = 0.8,
) -> bool:
    mic_text = _norm(mic.text)
    for c in client_recent:
        if mic.start < c.end + overlap_s and mic.end > c.start - overlap_s:
            if SequenceMatcher(None, mic_text, _norm(c.text)).ratio() >= threshold:
                return True
    return False
