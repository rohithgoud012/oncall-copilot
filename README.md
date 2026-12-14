# OnCall Copilot

**Version 1.0.0** - a Windows desktop side panel for on-call support engineers. It listens to both
sides of a live phone or video call, transcribes them in real time, and suggests what to say next
and what to check next, using the Claude Code CLI on your own Claude subscription (no Anthropic API key).

```
 call audio (speaker loopback + your mic)
        |
        v
 ElevenLabs Scribe Realtime  -->  live transcript (client / engineer)
        |
        v
 turn gates --> Claude Haiku  --> "SAY: ..." / "NEXT: ..." suggestions   (Answer button / hotkey)
        |-----> Claude Sonnet --> "Think deeper" troubleshooting analysis
        '-----> Claude Sonnet --> end-of-call report + client email draft
```

## Requirements

| Need | Details |
|---|---|
| OS | Windows 10/11 (audio capture uses WASAPI loopback) |
| Python | 3.11 or newer (only to run from source) |
| Claude Code CLI | Native installer (`claude.exe` on PATH), signed in with `claude auth login` on a Claude Pro/Max subscription |
| ElevenLabs account | An API key with Speech-to-Text access. **Call audio is sent to ElevenLabs** for transcription, and an internet connection is required. Get permission from your employer and tell call participants where required. |
| Visual C++ Redistributable | Current version (see Known environment notes) |

## Quick start (from source)

```powershell
git clone https://github.com/yashwanth312/oncall-copilot.git
cd oncall-copilot
python -m venv .venv
.venv\Scripts\python -m pip install -e .[dev]

# 1. Sign in to Claude (once)
claude auth login

# 2. Give the app your ElevenLabs key (current session; use System Environment Variables to persist)
$env:ELEVENLABS_API_KEY = "your-key-here"

# 3. Check the Claude connection - expect GREEN
.venv\Scripts\python -m oncall_copilot health

# 4. Start the panel
.venv\Scripts\python -m oncall_copilot
```

Alternatively put the key in `src/oncall_copilot/local_secrets.py` as
`ELEVENLABS_API_KEY = "..."`. That file is gitignored; never commit it.

## Step-by-step: your first call

1. **Set up audio.** Leave `audio.loopback_device` and `audio.mic_device` as `null` in
   `config/settings.yaml` to use the Windows default speaker and microphone. Whatever plays the
   client's voice (softphone, Teams, Zoom, a headset) must be the default *playback* device, and
   your headset mic the default *recording* device. To pick other devices, put their names there.
2. **Tailor it to you.** Edit `config/engineer.yaml` (your name, company, role, tone, phrases to
   prefer or avoid, sign-off). The defaults are placeholders.
3. **Start the panel.** It opens a side panel that stays on top. A status cue shows whether Claude
   and speech are ready. A red cue explains the fix (see Troubleshooting).
4. **Take the call.** Words appear live in the transcript, labelled client or engineer.
5. **Ask for help.** Press **Answer** (or `Ctrl+Shift+Space`) to get a suggested reply and next
   step based on everything said so far, including words still being spoken.
6. **Go deeper when stuck.** Press **Think deeper** for a Sonnet troubleshooting analysis
   (cooldown: 60 s by default).
7. **End the call.** The app suggests ending the call after a silence (45 s by default). Ending it
   produces a post-call report and a client email draft, saved under `%APPDATA%\OnCallCopilot`.

Suggestions never promise anything or state a time: the prompts ask Claude not to, and
`brain/promises.py` strips any sentence that still does, even where a playbook asks otherwise.
Set `gates.auto_answer: true` to also get an answer automatically after each client question.

## Try it without a live call

Replay runs the full pipeline on a script, a saved call folder, or a WAV pair. It uses real
subscription tokens but needs no microphone or ElevenLabs key for scripted input.

```powershell
.venv\Scripts\python -m oncall_copilot replay samples/troubleshooting.json
.venv\Scripts\python -m oncall_copilot usage        # token table per purpose
```

Other samples: `samples/status_check.json`, `samples/escalation.json`.

## Customising

| File | Purpose |
|---|---|
| `config/engineer.yaml` | Who you are, tone, phrases, sign-off |
| `config/settings.yaml` | Models, speech settings, gates, timers, hotkey, window size |
| `playbooks/` | Per-situation guidance (troubleshooting, escalation, status check, difficult client, NOC stack) - rewrite these for your own environment |
| `prompts/` | Live, deep and report prompts |
| `knowledge/` | Your own notes and PDFs, searched locally (BM25) each turn |

Useful settings: `stt.keywords` (names and codes to recognise), `stt.language`,
`claude.stages.*.model`, `gates.min_gap_s`, `ui.hotkey`, `ui.always_on_top`, `audio.keep_audio`
(save call audio to disk; off by default), `paths.data_dir`.

## Data, privacy and cost

- Call audio goes to ElevenLabs; transcript text and playbook/knowledge excerpts go to Claude via your CLI login.
- Local data (calls, `oncall.log`, `usage.jsonl`) lives in `%APPDATA%\OnCallCopilot`. Nothing is written to this repo.
- Claude usage counts against your subscription limits; a live turn is about 150 output tokens (see Baseline).

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Claude CLI not found" | Install Claude Code with the native installer so `claude.exe` is on PATH |
| "Claude CLI found as an npm shim" | Replace the npm install with the native installer |
| "Speech unavailable - Set ELEVENLABS_API_KEY and restart" | Set the key (see Quick start) and restart |
| Not signed in | Run `claude auth login` |
| Only one side transcribed | Check the default playback and recording devices in Windows Sound settings |
| Settings rejected on start | See Upgrading |

## Windows build

One folder, `dist/oncall-copilot/oncall-copilot.exe`:

    .venv/Scripts/python -m PyInstaller oncall_copilot.spec --noconfirm

Run the tests with `.venv/Scripts/python -m pytest`.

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

Scribe is the only speech backend, and the settings file changed with it. If you copied an old
`config/settings.yaml` beside the exe (keys such as `stt.backend`, `stt.model`, `stt.num_threads`,
`stt.device` or a whole `vad:` section), delete it or replace it with the new bundled copy and
re-apply your edits. Otherwise the app won't start: the settings check rejects the old keys.

## Known environment notes

- An old `msvcp140.dll` (Anaconda, or bundled with other software) shadows the System32 one and
  crashes native libraries (soxr). The app loads System32's MSVC runtime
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
