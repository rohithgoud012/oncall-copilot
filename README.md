# OnCall Copilot

Windows desktop side panel that listens to an on-call support call (local Whisper transcription)
and suggests what to say next via the Claude Code CLI (subscription login, no API keys).

Prerequisite: Claude Code CLI installed and signed in.

    python -m venv .venv
    .venv/Scripts/python -m pip install -e .[dev]
    .venv/Scripts/python -m pytest
