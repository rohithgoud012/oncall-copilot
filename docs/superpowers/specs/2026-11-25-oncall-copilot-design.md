# OnCall Copilot — Design

*Date: 2026-11-25 · Status: draft for approval (rev 2: subscription access and model tiering) · Working name: OnCall Copilot*

## 1. Intent

On-call engineers take client calls that range from a quick status check to a long troubleshooting session. OnCall Copilot is a Windows desktop **intelligence layer** that sits beside whatever app the engineer uses to take calls. It listens to both sides of the call and:

1. **During the call:** tells the engineer what to say next (an exact short script), which clarifying questions to ask, and what to try next technically. It also helps keep the conversation productive, for example by calming a frustrated client or pulling a rambling call back on track.
2. **After the call:** produces a complete analysis of what happened, plus next steps if the investigation is still open.

The point is better outcomes per call: faster resolution, fewer missed questions, and consistent handling whatever the engineer's experience level. A company-specific knowledge base will be added later. The design has to make adding it, and tuning the guidance, cheap.

## 2. Goals, non-goals, anti-goals

**Goals**
- Capture the client's audio (speaker output) and the engineer's audio (microphone) separately. This must work with any calling app on Windows.
- Show live guidance about 3 seconds after the client finishes speaking.
- Guidance covers: what to say, what to ask, the troubleshooting path, and conversation cues.
- Handle every call type: status check, troubleshooting, escalation, complaint, information request, other.
- Produce an end-of-call report with a summary, root cause or current hypothesis, next steps with owners, a client follow-up draft, and an internal ticket note.
- **Use as few Claude tokens as possible without lowering guidance quality** (user rule). Every stage uses the cheapest model that does the job; code handles everything it can before the model is called.
- **Run on the engineer's Claude subscription** through the Claude Code CLI, not the paid API. Check that connection at startup so the tool doesn't fail mid-call.
- Guidance behaviour is tunable without code changes: prompts, playbooks and the engineer profile are plain files.
- A replay harness runs recorded or scripted calls through the pipeline, so guidance can be tuned without live calls.

**Non-goals (v1)**
- Recording consent. The call system already handles it.
- Speaking to the client, or acting on the engineer's behalf. The tool only advises.
- Ticketing-system integration. Planned later; v1 accepts pasted ticket text.
- The knowledge base content itself. v1 ships the plug-in point and an empty `knowledge/` folder.
- Automatically detecting when a call starts. The engineer clicks Start.
- Non-English calls, a central server, or a multi-engineer dashboard.

**Anti-goals** (failures even if everything "works")
- **Panel churn.** If guidance redraws every few seconds, it distracts more than it helps. Only update when something meaningful changed.
- **Confident wrong technical advice.** Guidance must separate knowledge-base-backed steps from general reasoning. It must never invent facts about the client's environment or account.
- **Walls of text, or a busy screen.** The engineer is mid-conversation, so the interface must be as simple as possible (user rule).
  - The live view shows **one script and one next action**, nothing more.
  - Everything else is hidden until asked for.
  - "Say this" stays at 1–2 sentences.
- **Robotic scripts.** Scripts must sound like the engineer, shaped by their profile, not like a call-centre bot.
- **Losing the call record when Claude is unavailable.** Capture and transcription never depend on Claude. If Claude drops mid-call, guidance pauses but the transcript keeps going and the report is generated later.
- **Spending tokens to save effort in code.** Never call a model for something a regex, lookup or rule can do.

## 3. Constraints

- Windows 10/11 desktop. Target hardware is laptops with Intel integrated graphics (no NVIDIA GPU). No specific laptop spec is required: model size is a setting.
- Audio stays on the machine. Only text transcripts and context go to Claude.
- **Claude access is the Claude Code CLI (`claude`), signed in to the engineer's own Claude subscription.**
  - Each engineer signs in with their own account on their own laptop. Logins are never shared; subscription use is per person.
  - Headless calls can't see how much of the 5-hour or weekly allowance is left, so the app must react cleanly to "limit reached" errors.
- Claude doesn't accept audio input, so transcription is local Whisper.
- The engineer may use a headset or laptop speakers. Both must work, and speakers introduce echo (see §5.1).

## 4. Approaches considered

| Approach | Trade-off | Outcome |
|---|---|---|
| **A. Python core + HTML side panel (pywebview)** | Best audio and AI tooling, fastest prompt and knowledge-base iteration, easy replay testing. The installer is less polished. | **Chosen.** The project's value is guidance quality, so iteration speed wins. The UI is HTML and can be swapped later. |
| B. Electron (TypeScript) | Polished app and auto-update, but a heavier install and clunkier tuning and testing. | Rejected |
| C. Native C#/.NET | Most native audio, but slowest iteration and less AI tooling. | Rejected |

**Transcription:** cloud streaming (Deepgram/Azure) and local Whisper were considered. **Local Whisper was chosen by the user.** Windows' built-in speech recognition was rejected: its modern API only hears the default microphone, on Windows 10 it sends audio to the cloud, and the offline SAPI engine is poor at free-form speech.

**Claude access:**

| Option | Trade-off | Outcome |
|---|---|---|
| Anthropic API via SDK | Fastest per call, but pay-per-token billing. | Rejected by the user |
| **Claude CLI on the subscription, one long-running session per call for live guidance** | Billed against the subscription allowance. Measured on this machine (CLI 2.1.295, Haiku, low effort): **0.76–0.92 s per turn**, about 60 output tokens. | **Chosen for live guidance** |
| Claude CLI, one process per request | Simple, but measured **2.7–3.9 s per call** because each one starts a process. | **Used only where latency doesn't matter** (deeper analysis, end-of-call report, health ping) |

**Models:** the user ruled out Claude Opus everywhere, on token grounds. Lower tiers handle the live work, and Sonnet is the ceiling (§5.5).

## 5. Architecture

```
 ┌───────────── Engineer's laptop ─────────────────────────────────────────┐
 │                                                                         │
 │  Speaker output ──► WASAPI loopback ─┐                                  │
 │  (client voice)                      ├─► VAD/segmenter ─► Whisper ─┐    │
 │  Microphone ──────► WASAPI capture ──┘   (per channel)  (OpenVINO, │    │
 │  (engineer voice)                                       Intel GPU) │    │
 │                                                                    ▼    │
 │                                Call session (transcript, facts, case    │
 │                                state) ──► SQLite/JSONL                  │
 │                                                │                        │
 │   Code gates (backchannel filter, debounce) ───┤                        │
 │   Knowledge source (BM25 over knowledge/) ─────┤                        │
 │   Playbooks + engineer profile ────────────────┤                        │
 │                                                ▼                        │
 │                     Guidance engine ──► Claude CLI (subscription login) │
 │                       │  live: Haiku, persistent session ───────────────┼──► Claude
 │                       │  deep: Sonnet, on demand, one-shot              │
 │                       │  report: Sonnet, one-shot                       │
 │                       ▼                                                 │
 │             Side panel (pywebview, always-on-top) + connection status   │
 └─────────────────────────────────────────────────────────────────────────┘
```

### 5.1 Audio capture — `audio/`
- Two WASAPI streams: **loopback of the render device** (what the client says) and **the capture device** (what the engineer says). Library: `PyAudioWPatch`.
- Defaults are the Windows default playback and recording devices. Both can be overridden in settings, for when the calling app routes to a specific headset.
- Each stream is resampled to 16 kHz mono and tagged with its speaker (`client` / `engineer`). Separate channels give speaker labels with no diarization.
- **Echo handling:** on laptop speakers, the mic also hears the client. A mic segment that overlaps a client segment in time, with high text similarity, is dropped as echo. The UI recommends a headset but doesn't require one.

### 5.2 Voice activity detection and segmentation — `audio/vad.py`
- Silero VAD per channel. An utterance ends after about 600 ms of silence or 15 s of continuous speech. Both values are configurable.
- Finished utterances go onto the transcription queue with start and end timestamps.

### 5.3 Transcription — `stt/`
- `Transcriber` interface: `transcribe(audio, speaker, prompt_hint) -> Segment`.
- **Default: `OpenVinoWhisperTranscriber`.** It uses OpenVINO GenAI `WhisperPipeline` on `device="GPU"` (Intel graphics), falling back to `"CPU"` if the GPU is unavailable. The default model is `whisper-small.en`, exported to OpenVINO format at first run or install. `base.en` and `medium.en` are settings.
- **Fallback: `FasterWhisperTranscriber`** (CPU int8), for machines where OpenVINO misbehaves.
- **Vocabulary hint:** Whisper's initial prompt is filled with product names and error terms. In v1 these come from `config/vocabulary.txt`; later they come from the knowledge base.
- Expected latency: about 0.5–2 s per utterance with the small model on Intel graphics.

### 5.4 Call session — `session/`
- One `CallSession` per call holds:
  - the ordered transcript segments `{speaker, start, end, text}`
  - pasted ticket context (optional, entered at Start)
  - captured facts (ticket #, environment, error messages, impact, timestamps)
  - the **case state** (below)
  - the guidance history
- Saved under `%APPDATA%\OnCallCopilot\calls\<call-id>\`: `transcript.jsonl`, `state.json`, `report.md`, `report.json`, plus a SQLite index of calls.
- Saving the audio is **off by default**. When on, two WAVs are saved per call so real calls can feed the replay harness during tuning.

### 5.5 Guidance engine — `brain/`

#### 5.5.1 Claude access layer — `brain/claude_cli.py`
Based on the `claude-on-subscription` helper. Every Claude invocation goes through this one module:
- **Uses the subscription:** `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` are removed from the child environment, so the CLI uses the subscription login. Never `--bare`, which forces API-key billing.
- **Loads nothing it doesn't need:**
  - `--tools ""`, an empty `--strict-mcp-config`, `--setting-sources ""`, `--disable-slash-commands`, `--no-session-persistence`
  - runs from a neutral temp directory
  - `--system-prompt-file` replaces Claude Code's default agent prompt
- **Two modes:**
  - `LiveSession`: one persistent process per call (`--input-format stream-json --output-format stream-json --verbose`). New messages are written to stdin, and each `result` event is read as one reply.
  - `one_shot()`: a single `claude -p --output-format json` call.
- **Failure handling:** each timeout is set above the measured p95 for that route. On timeout, the whole process tree is killed. One retry at most.
- **Usage log:** one JSONL row per call, tagged with a `purpose` (`live`, `deep`, `report`, `ping`). `oncall-copilot usage` prints tokens, cache hit %, and p50/p90 latency per purpose.
- **Backend interface:** `ClaudeBackend` is an interface, with `CliSubscriptionBackend` as the v1 implementation. An API-key backend could be added later without touching the rest. It's not built in v1.

#### 5.5.2 Model tiering (cheapest model that does the job)

| Stage | Model | Effort | Mode | When it runs |
|---|---|---|---|---|
| Live guidance: say-this, ask-next, cues, facts, call type | **Haiku** | low | persistent session | when the gates pass (§5.5.3) |
| Deeper troubleshooting: hypotheses and next diagnostic step | **Sonnet** | low (raise only if testing shows a need) | one-shot, background | only when Haiku flags `needs_deeper: true` or the engineer presses **Think deeper**; at most once every 60 s |
| End-of-call report | **Sonnet** | medium | one-shot | once, at End call |
| Connection check | Haiku | low | one-shot | app start (§5.6) |

- Model names are set in `config/settings.yaml`, using the aliases `haiku` and `sonnet`. They can be pinned to full model IDs for reproducible results.
- Effort settings are confirmed by reading `thinking_tokens` in the usage report, never assumed. The skill measured that `--effort` barely moves Haiku 5.5's reasoning.
- **Tuning rule:** a stage moves up a tier only when a replay comparison shows Haiku's output is worse. Moves down are tested the same way.

#### 5.5.3 Token-minimisation rules (code first, model second)
1. **Backchannel gate.** Client utterances that are only acknowledgements don't trigger a turn. That means "ok", "yeah", "sure", "mm-hmm", "thanks", "one sec", or anything under 4 words without a question mark. They're held and sent with the next real turn.
2. **Debounce.** At most one automatic turn per client turn, after about 1 s of quiet on both channels. Bursts are merged, and automatic turns are at least 6 s apart. The **Help me now** hotkey bypasses both limits.
3. **Deltas only.** The live session already holds the conversation, so each turn sends only the new transcript lines since the last turn.
4. **Session rotation.** After about 25 turns, or when context passes a set size, the live session is restarted. It's seeded with the compact case state plus the last few lines, which stops long calls from re-reading an ever-growing history. The case state is kept in code from the facts in each reply.
5. **Static text is cached.** The live system prompt (rules, engineer profile, short playbooks, output schema) is a byte-identical file, so the server-side cache hits. Nothing variable goes in it: no timestamps, no ticket text.
6. **Knowledge-base snippets only when relevant.** Snippets are sent only above a BM25 score threshold, and never twice in the same session (deduped by snippet ID). At most 3 snippets of 600 characters each.
7. **Small outputs.** JSON only, with character limits per field, and unchanged fields left out. When nothing meaningful changed, the reply is just `{"chg":0}`, which doubles as the anti-churn signal.
8. **Compact inputs for one-shot calls.** The deep analysis gets case state plus the last 20 lines. The report gets a compacted transcript (consecutive same-speaker lines merged, filler words removed) plus case state, but not the guidance history.
9. **Pre-warm instead of re-pay.** The live session starts when the engineer clicks **Start call**. A tiny first turn caches the system prompt and doubles as a live connection check, so the first real guidance is fast.

#### 5.5.4 Live guidance output (Haiku)
Shaped by the simple UI: the model returns only what the main view shows, plus a little for the drawer. Each field has a character limit, and unchanged fields are left out:
- `chg`: 0 or 1. When 0, the panel keeps the current card and only merges facts.
- `say`: an exact script, 1–2 sentences, in the engineer's voice. This is the main view.
- `next`: **one** action, `{kind: ask|do, text, src}`. `ask` is the single best clarifying question; `do` is the next troubleshooting step. `src` is `kb:<doc>` or `general`. This is the main view.
- `cue`: at most one short conversation note, sent only when it matters, e.g. "Client is frustrated, acknowledge first". Shown on the main view only when present.
- `alt`: up to 2 alternative questions. Drawer only.
- `type`: call type. Drawer only.
- `facts`: newly captured facts. Drawer only.
- `needs_deeper`: true when the evidence calls for real diagnosis, which hands off to Sonnet.

The **Sonnet deep analysis** returns `hypotheses[]` (each with likelihood, evidence and `src`), `next_steps[]` and `ruled_out[]`. These merge into the Troubleshooting card and into case state, so later Haiku turns build on them.

#### 5.5.5 Knowledge source — `kb/`
- Interface: `KnowledgeSource.search(query, k) -> [Snippet{id, doc, section, text, score}]`.
- v1: `LocalBM25Source` indexes Markdown, text and PDF files in `knowledge/` with `rank_bm25`. The query comes from the last few client utterances plus the current hypotheses. Retrieval is local and free, with no tool round-trip to Claude.
- When the real knowledge base arrives, its structure decides whether to keep BM25, add embeddings, or call an existing search API. Only this module changes.

#### 5.5.6 End-of-call report (Sonnet)
- Triggered by the panel's **End call** button. After 45 s of silence on both channels, the panel suggests ending; it never ends a call on its own.
- **Report** (`report.md` + `report.json`):
  - summary and call type
  - the client's issue in their words
  - timeline of what was tried
  - root cause (confirmed or suspected, with evidence)
  - resolution status: `resolved` / `in_progress` / `escalated` / `info_only`
  - next steps, each with an owner (engineer / client / other team) and a suggested due time
  - open questions
  - a client follow-up email draft
  - an internal ticket note draft
  - coaching notes for the engineer: what went well and what to try next time
- All of that comes from **one** call, with an output length cap.
- If Claude is unavailable, the report is queued, and the post-call view shows **Generate report** to retry.

#### 5.5.7 Tuning surfaces (all plain files)
- `config/engineer.yaml`: name, company, tone (formal/friendly), verbosity, experience level, preferred phrasing and sign-offs, phrases to avoid.
- `playbooks/*.md`: one per call type (`status_check`, `troubleshooting`, `escalation`, `difficult_client`) plus `_base.md`. Each says how this team wants that kind of call run, kept short because they go into the live system prompt.
- `prompts/*.md`: `live_guidance.md`, `deep_troubleshoot.md`, `post_call_report.md`, with placeholders for profile, playbooks and schema.

### 5.6 Connection and authentication health — `brain/health.py`
The goal is to never discover a dead connection mid-call.

**At app start** (blocks the Start call button until done, usually under 5 s):
1. **CLI present:** `claude --version` runs and returns a version, which is logged.
2. **Signed in to a subscription:** `claude auth status --json` runs with the API key removed from the environment. It must report `loggedIn: true` and `authMethod: "claude.ai"`. The subscription type is shown, e.g. `pro`. This costs no tokens.
3. **Live round-trip:** one tiny Haiku one-shot (`purpose=ping`, about 1K input tokens, a few output tokens) proves the network, the login and the remaining allowance all work.

**At Start call:**
- `auth status` runs again (free).
- The live session's pre-warm turn (§5.5.3 rule 9) is the round-trip check, so no extra ping is needed.

**While idle:** `auth status` runs every 10 minutes. It costs no tokens. There are no token-costing pings while idle.

**Status pill in the panel header:**
- 🟢 **Connected**
- 🟡 **Degraded**: last call slow or retried
- 🔴 **Offline**: shows the exact fix, e.g. "Run `claude auth login`", "Subscription limit reached", "No network"

When the status is red, Start call still works, but it's labelled **transcript-only**.

**Mid-call failure:**
1. A failed live turn is retried once, then the live session is respawned once. It's seeded from case state, so nothing is lost.
2. If that fails, a banner reads "Guidance paused — transcript still recording". Capture and transcription keep going.
3. A background re-check runs every 30 s using `auth status` plus a session respawn. Guidance resumes automatically when it succeeds.
4. Usage-limit errors are recognised from the CLI's error text and shown plainly, with the reset time if the CLI provides one.

### 5.7 Side panel UI — `ui/`
pywebview window, about 380 px wide, always on top, docked to the right edge of the screen. The Python↔JS bridge uses pywebview's `js_api` for calls in and `evaluate_js` for pushed events. Plain HTML, CSS and JS, with no frontend build step.

**Design rule: as simple as possible.** Glancing at the panel mid-sentence should take under 2 seconds.
- **Main view, two blocks only:**
  - **Say this**, in large text.
  - **Next**: one line, either a question to ask or a step to do.
- **One optional cue line**, shown only when something matters.
- **One drawer** ("More ▾"), collapsed by default, holding everything else.
- **Two buttons:** Help me and End call.
- **Nothing else on the main view:** no percentages, call-type labels, tables, multiple lists or scrolling.
- **Status is a single dot.** Text appears next to it only when something is wrong.
- **Calm updates:**
  - New guidance fades in, with a brief highlight on what changed.
  - The text never changes while the engineer is speaking (detected from the mic channel), so it doesn't move while they're reading it aloud.
  - `chg:0` means no redraw at all.
- **Plain language:** source tags appear only as a small "KB" badge on the Next line when the step comes from the knowledge base.

**Live view** (default):
```
┌─ ● 12:43 ───────────────────────── [End call] ┐
│                                               │
│  SAY THIS                                     │
│  "Thanks, that helps. Can you tell me         │
│   exactly when the sync errors started?"      │
│                                               │
│  NEXT  Ask if anything changed on Monday      │
│                                               │
│  ⚠ Client sounds frustrated, acknowledge first │  ← only when present
│                                               │
├───────────────────────────────────────────────┤
│  More ▾                         [ Help me ]   │
└───────────────────────────────────────────────┘
```

**Drawer open** (only when the engineer wants it):
```
│  More ▴                                       │
│  Other questions   · Is it every user?        │
│  Troubleshooting   Likely: expired API token  │
│                    Done ✓ service status green│
│                    [Think deeper]             │
│  Facts             #4521 · prod · since Mon   │
│  Transcript ▸                                 │
```

**Idle view:**
```
┌─ ● Ready ─────────────────────────────────────┐
│                                               │
│              [  Start call  ]                 │
│                                               │
│   + Add ticket details (optional)             │
└───────────────────────────────────────────────┘
```

**Post-call view:**
- A 3-line summary.
- The next steps with owners.
- Two buttons: **Copy client email** and **Copy ticket note**.
- **Open full report** for everything else.

**Errors** reuse the cue line, e.g. "⚠ Guidance paused — transcript still recording", with the fix shown beside the status dot.

### 5.8 Replay harness — `replay/`
CLI: `oncall-copilot replay <call-dir | client.wav engineer.wav | script.json> [--speed realtime|fast] [--live-model haiku|sonnet]`.
- Runs the same pipeline without the UI, including the gates, so token use in replay matches live use. Audio replay goes through VAD and Whisper; a text script skips straight to the transcript.
- Outputs a guidance timeline (what the panel would have shown, and when), the final report, and a **token summary per purpose**. All of it is Markdown, for side-by-side comparison while tuning prompts, playbooks and model tiers.
- Ships with 3 synthetic sample scripts: a status check, a troubleshooting call, and a frustrated escalation.
- This is the foundation for a proper eval set once real calls and the knowledge base exist.

### 5.9 Configuration
`config/settings.yaml` holds:
- audio devices and VAD thresholds
- Whisper model and device
- hotkeys and audio retention
- per-stage Claude model and effort
- gate thresholds: backchannel list, minimum gap, rotation size
- timeouts

There are no API keys anywhere in the app. Authentication is the CLI's own login.

## 6. Project layout

```
pyproject.toml            Python 3.11+, deps: pyaudiowpatch, silero-vad (onnx), openvino-genai,
                          faster-whisper, pywebview, rank-bm25, pypdf, pydantic, pyyaml, keyboard
                          (external prerequisite: Claude Code CLI installed and signed in)
config/                   settings.yaml, engineer.yaml, vocabulary.txt
playbooks/                _base.md, status_check.md, troubleshooting.md, escalation.md, difficult_client.md
prompts/                  live_guidance.md, deep_troubleshoot.md, post_call_report.md
knowledge/                (empty — knowledge base drops in here)
samples/                  synthetic call scripts for replay
src/oncall_copilot/
  app.py                  wiring + lifecycle (start/end call)
  audio/                  capture.py, vad.py, echo.py
  stt/                    base.py, openvino_whisper.py, faster_whisper.py
  session/                models.py, store.py
  brain/                  claude_cli.py, health.py, live.py, deep.py, report.py,
                          gates.py, state.py, schemas.py, usage.py
  kb/                     base.py, local_bm25.py
  ui/                     bridge.py, web/{index.html, app.js, styles.css}
  replay/                 cli.py
tests/
```

## 7. Build milestones (the skeleton)
1. **Claude access and health:** the CLI layer, startup checks, status pill and usage log. This comes first because everything else depends on it.
2. **Live transcript:** audio capture, VAD, OpenVINO Whisper, and the transcript showing in the panel with speaker labels.
3. **Live guidance:** the gates, the Haiku live session with pre-warm and rotation, case state, anti-churn behaviour, and the hotkey. Then the Sonnet deep analysis.
4. **End-of-call report:** the Sonnet report, the post-call view, and the queued retry.
5. **Tuning loop:** the replay harness with token summaries, sample scripts, profile and playbook files, and the knowledge-source interface with BM25.
6. **Packaging:** a PyInstaller one-folder build, first-run model export, and a prerequisite check for the Claude CLI.

When all six are done, the skeleton is complete. Next comes tuning the guidance to the engineer's requirements and plugging in the knowledge base.

## 8. Calls made by the designer (not yet confirmed by the user)
- **Engine and model:** OpenVINO GenAI on Intel graphics, with faster-whisper as the CPU fallback; `small.en` as the default model.
- **Call start:** the engineer clicks Start; there's no automatic detection.
- **Model tiers:**
  - Haiku for live guidance.
  - Sonnet only for on-demand deeper troubleshooting and the end-of-call report.
  - No Opus anywhere.
  - A tier changes only on replay evidence.
- **Live latency:** a persistent CLI session for live guidance, chosen on measured latency (about 0.8–0.9 s vs about 3 s per call).
- **Gate values:** under 4 words without a question counts as backchannel; automatic turns at least 6 s apart; rotation every 25 turns. These are starting values, to be tuned in replay.
- **Simple UI:**
  - The main view shows one script, one next action and an optional cue; everything else lives in a single collapsed drawer.
  - Text never changes while the engineer is speaking.
  - The live output schema was trimmed to match, which also saves output tokens.
- **Health checks:** free `auth status` checks while idle; a token-costing ping only at app start, with the pre-warm turn standing in at call start.
- **Mid-call failure:** guidance pauses, but transcript capture never stops.
- **Retention:** audio is not kept by default; transcripts and reports are kept locally.
- **Echo:** text-similarity de-duplication rather than acoustic echo cancellation.

## 9. Left to the builder
- Exact prompt wording and JSON field limits (the tuning phase will rework them anyway).
- The stream-json message format details and the result-event parsing. Verify them against the installed CLI version; the measurement used CLI 2.1.295.
- Threading model (asyncio vs worker threads) for capture, transcription and Claude calls.
- Exact OpenVINO model export command and versions. Verify the `WhisperPipeline` API against the current openvino-genai docs.
- How to detect usage-limit and auth errors from the CLI's output text. Collect real samples where possible.
