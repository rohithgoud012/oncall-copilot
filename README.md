# OnCall Copilot

Windows desktop side panel that listens to an on-call support call (local streaming transcription)
and suggests what to say next via the Claude Code CLI (subscription login, no API keys).

## Install

Prerequisite: the Claude Code CLI, installed and signed in on your subscription (no API keys):

    claude auth login

Use the native Claude Code installer (it puts `claude.exe` on PATH). The npm package installs a
`claude.cmd` shim, which the app will not run (cmd.exe mangles the empty-string and JSON
arguments the isolation flags need); with only the shim on PATH the panel shows a red
"Claude CLI found as an npm shim" message. If `claude` is not on PATH the panel shows a red
"Claude CLI not found" message with the fix; either way the app still opens and transcript-only
calls work.

From source:

    python -m venv .venv
    .venv/Scripts/python -m pip install -e .[dev]
    .venv/Scripts/python -m pytest
    .venv/Scripts/python -m oncall_copilot            # run the panel (also: health | replay | usage)

Windows build (one folder, `dist/oncall-copilot/oncall-copilot.exe`):

    .venv/Scripts/python -m PyInstaller oncall_copilot.spec --noconfirm

## Using the panel

Guidance is on demand: press the **Answer** button or the hotkey (`ui.hotkey`, default
Ctrl+Shift+Space) to send what has been said so far, including words still being spoken, and get
a suggested reply. Set `gates.auto_answer: true` to also answer automatically after each client
question. **Think deeper** runs a Sonnet troubleshooting analysis.

## First run

The speech model is not bundled. On first run the panel shows "Preparing speech model..." while
the sherpa-onnx streaming model `sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25`
is downloaded from the sherpa-onnx GitHub releases into `%APPDATA%/OnCallCopilot/models` (internet
needed once). If that fails the cue reads "Speech model unavailable — Check the internet
connection and restart" and the call has no transcript. Run
`oncall-copilot health` to check the Claude connection (GREEN = ready). Calls, logs
(`oncall.log`) and usage live in `%APPDATA%/OnCallCopilot`.

## Tuning files

Edit these and restart (no rebuild when running from source):

- `config/engineer.yaml` - who you are and how you work
- `config/settings.yaml` - models, speech, gates, timers
- `playbooks/` - per-situation guidance; `prompts/` - live, deep and report prompts
- `knowledge/` - your own notes/PDFs, searched locally per turn

In the frozen build these folders are bundled under `_internal/`; to tune them, copy the folders
next to `oncall-copilot.exe` (a `config/settings.yaml` beside the exe makes it use that copy for
`config`, `prompts`, `playbooks` and `knowledge`).

## Upgrading

The streaming speech model replaced Whisper, and the settings file changed with it. If you
copied an old `config/settings.yaml` beside the exe (Whisper-era keys such as `stt.backend:
openvino`, `stt.device`, `vad.silence_ms` or a Whisper model name), delete it or replace it with
the new bundled copy and re-apply your edits. Otherwise the app won't start: the settings
check rejects the old keys.

## Known environment notes

- `onnxruntime` is pinned `<1.21`: newer builds fail to load on the target Windows 10 machine.
- An old `msvcp140.dll` (Anaconda, or bundled with other software) shadows the System32 one and
  crashes native libraries (onnxruntime, sherpa-onnx). The app loads System32's MSVC runtime
  before anything else, and the build excludes the bundled copies. Keep the Visual C++
  Redistributable current.

## Replay and usage

Run the same pipeline (gates, Haiku live turns, deep analysis, Sonnet report) headlessly on a
script, a saved call folder or a WAV pair, without a live call:

    oncall-copilot replay samples/troubleshooting.json [--speed fast|realtime] [--live-model haiku|sonnet] [--out-dir DIR]
    oncall-copilot replay <call-dir>
    oncall-copilot replay client.wav engineer.wav
    oncall-copilot usage [--log PATH]      # per-purpose token table (default: <data_dir>/usage.jsonl)

Scripts are `[{"t": seconds, "speaker": "client"|"engineer", "text": "..."}]` (see `samples/`).
Replay presses Answer for you whenever the turn gate says a reply is due, so it works with
`auto_answer: false`. `fast` (default) uses a virtual clock with no sleeping; `realtime` paces at call speed.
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
