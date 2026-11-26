# OnCall Copilot

Windows desktop side panel that listens to an on-call support call (local Whisper transcription)
and suggests what to say next via the Claude Code CLI (subscription login, no API keys).

Prerequisite: Claude Code CLI installed and signed in.

    python -m venv .venv
    .venv/Scripts/python -m pip install -e .[dev]
    .venv/Scripts/python -m pytest

## Replay and usage

Run the same pipeline (gates, Haiku live turns, deep analysis, Sonnet report) headlessly on a
script, a saved call folder or a WAV pair, without a live call:

    oncall-copilot replay samples/troubleshooting.json [--speed fast|realtime] [--live-model haiku|sonnet] [--out-dir DIR]
    oncall-copilot replay <call-dir>
    oncall-copilot replay client.wav engineer.wav
    oncall-copilot usage [--log PATH]      # per-purpose token table (default: <data_dir>/usage.jsonl)

Scripts are `[{"t": seconds, "speaker": "client"|"engineer", "text": "..."}]` (see `samples/`).
`fast` (default) uses a virtual clock with no sleeping; `realtime` paces at call speed.
Output is `replay-<name>-<YYYYmmdd-HHMMSS>.md` in `--out-dir` (default `<data_dir>/replays`) with a
`[mm:ss] SAY: ... / NEXT: ...` timeline, the report, and a "Tokens" table for that replay only
(its own `.usage.jsonl` sits next to it). Replays cost real subscription tokens.

## Baseline

`samples/troubleshooting.json` (22 lines, ~2.7 min), live = haiku/low, report = sonnet/medium,
measured 2026-11-26 against the real Claude CLI:

| purpose | calls | in | out | cache read | cache write | per call |
|---|---|---|---|---|---|---|
| live | 12 (pre-warm + 11 turns) | 24 | 1,794 | 35,746 | 3,977 | ~2 in, ~150 out, ~2,980 cache read, ~330 cache write |
| report | 1 | 2 | 979 | 0 | 2,052 | ~979 out, ~2,050 cache write |

Live cache hit rate was 90% (the static system prompt is cached); a live turn is ~150 output
tokens and ~1.6 s median wall time, the report ~1,000 output tokens and ~10 s.
