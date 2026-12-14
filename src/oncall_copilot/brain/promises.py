"""Backstop for "never promise anything or state a time to the client".

The prompts ask for it; this removes any sentence that still does. Pattern based, so it
catches common phrasings, not every possible one.
"""
from __future__ import annotations

import re

_NUM = (r"(?:\d+|a few|a couple of|a|an|one|two|three|four|five|six|ten|fifteen|twenty|thirty|"
        r"half an|the next|the)")
_UNIT = r"(?:seconds?|minutes?|mins?|hours?|days?|weeks?)"

# A commitment, whether or not the sentence ends in a question mark.
_PROMISE = re.compile(
    r"\b(?:i|we|someone|somebody|they|it|this|that|you|[a-z]+ (?:engineer|team|manager))"
    r"(?:'ll| will| shall)\b"
    r"|\b(?:i'm|i am|we're|we are) going to\b"
    r"|\b(?:i|we) (?:can )?(?:promise|guarantee|assure|commit|make sure)\b",
    re.IGNORECASE)

# Follow-up offers and times: fine inside a question, a commitment in a statement.
_STATED = re.compile(
    r"\b(?:will|shall)\b|'ll\b"
    r"|\b(?:call|ring|email|update|contact) you (?:back|again)\b"
    r"|\b(?:get|come) back to you\b"
    r"|\bkeep you (?:updated|posted|informed)\b"
    r"|\bhear (?:back )?from (?:us|me)\b"
    rf"|\bwithin (?:{_NUM} )?{_UNIT}\b"
    rf"|\bin (?:{_NUM} ){_UNIT}\b"
    rf"|\btakes? (?:about |around |only |just )?(?:{_NUM} ){_UNIT}\b"
    r"|\bby (?:today|tonight|tomorrow|end of (?:the )?(?:day|week)|close of business|"
    r"(?:mon|tues|wednes|thurs|fri|satur|sun)day|\d{1,2}(?::\d\d)? ?(?:am|pm|o'clock))\b"
    r"|\b(?:shortly|very soon|in a moment)\b",
    re.IGNORECASE)


def _is_commitment(sentence: str) -> bool:
    s = sentence.replace("’", "'")
    return bool(_PROMISE.search(s)) or (not s.rstrip().endswith("?") and bool(_STATED.search(s)))


def strip_promises(text: str) -> str:
    """Drop committing sentences, keeping the line layout (emails). May return ""."""
    lines: list[str] = []
    for line in text.split("\n"):
        kept = " ".join(s for s in re.split(r"(?<=[.!?])\s+", line.strip())
                        if s and not _is_commitment(s))
        if kept or not line.strip():
            lines.append(kept)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
