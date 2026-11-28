"""Junk guard for finished speech-to-text lines.

Drops lines that carry no speech (silence, lone fillers, empty text) and
collapses runaway repeats such as a recogniser looping one phrase many times.
"""

from __future__ import annotations

import re

FILLERS = frozenset({"um", "uh", "uhm", "hmm", "mm", "mhm", "ah", "er", "erm"})

_NON_WORD = re.compile(r"\W+")
_HAS_WORD = re.compile(r"\w")


def _key(token: str) -> str:
    return _NON_WORD.sub("", token).lower()


def collapse_repeats(text: str, min_run: int = 3) -> str:
    """Collapse consecutive repeats of an n-token phrase (n from 8 down to 1).

    A phrase repeated ``min_run`` or more times in a row is kept once, using the
    first occurrence's original tokens. Two repeats are left alone.
    """
    tokens = text.split()
    keys = [_key(t) for t in tokens]

    for n in range(8, 0, -1):
        out_tokens: list[str] = []
        out_keys: list[str] = []
        i = 0
        while i < len(tokens):
            block = keys[i:i + n]
            run = 1
            if len(block) == n:
                while keys[i + run * n:i + (run + 1) * n] == block:
                    run += 1
            if run >= min_run:
                out_tokens.extend(tokens[i:i + n])
                out_keys.extend(keys[i:i + n])
                i += run * n
            else:
                out_tokens.append(tokens[i])
                out_keys.append(keys[i])
                i += 1
        tokens, keys = out_tokens, out_keys

    return " ".join(tokens).rstrip(",")


def clean_final(text: str, had_voice: bool) -> tuple[str | None, str]:
    """Return ``(cleaned, "")`` to keep a line, or ``(None, reason)`` to drop it.

    Reasons: ``"no_voice"``, ``"empty"``, ``"filler"``.
    """
    if not had_voice:
        return None, "no_voice"
    if not _HAS_WORD.search(text):
        return None, "empty"
    tokens = text.split()
    if len(tokens) == 1 and _key(tokens[0]) in FILLERS:
        return None, "filler"
    return collapse_repeats(text), ""
