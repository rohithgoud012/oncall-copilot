# OnCall Copilot — Live transcription and dashboard (phase 1)

Status: draft for approval · 2026-11-27 · supersedes parts of
[2026-11-25-oncall-copilot-design.md](2026-11-25-oncall-copilot-design.md) (§5.2, §5.3, §5.5.4 turn gating, §5.7 UI).

## 1. Intent and why

After the first real test call (`calls/20261127-180728-9a6d`) the engineer could not trust the app:

- **Transcript wrong.** About 30 of the 38 engineer-side lines were invented by Whisper: "ExampleService", "ExampleProduct, ERR.",
  "Thank you very much, see you again soon!", and one line repeating "ERR.SYNC.TIMEOUT" about 50 times. Whisper repeats its
  prompt hint (`config/vocabulary.txt`, still placeholder words) when it hears silence or noise.
- **Junk reached Claude.** The case state gained a false fact, "Error seen: ERR.SYNC.TIMEOUT (repeated in engineer notes)".
- **Slow.** Text only appears after a 0.6 s pause, then a whole-sentence Whisper pass on CPU through one shared worker. The log
  showed "transcription is falling behind: 10.4 s of audio waiting".
- **Pauses split thoughts** into fragments ("There is a red icon" / "and it says sync policy." / "ErrorCode403").
- **No visibility.** Nothing showed whether the app was transcribing or calling Claude, or what Claude was sent.

Reference product: Parakeet AI (an interview copilot). It shows the live transcript and a "Listening…" status on screen, and
has a manual **Answer** button next to an **Auto Answer** toggle. This phase copies the visibility and the manual button.

## 2. Goals, non-goals, anti-goals

**Goals**
1. Words appear on screen while they are spoken (target: within about 1 s), for both the client and the engineer.
2. Transcribed text goes to Claude as is. No glossary, no term replacement, no extra clean-up model call.
3. Invented "junk" lines (text from silence or noise, runaway repeats) never reach the screen or Claude.
4. Claude is called for an answer only when the engineer presses **Answer** (button or hotkey).
5. A wide dashboard (layout B) shows at all times:
   - the live transcript
   - what the app is doing
   - a spinner whenever any Claude call runs
   - exactly what Claude was sent

**Non-goals (phase 1)**
- Auto Answer. The turn gate stays in code, switched off by a setting.
- A glossary or term boosting. Product terms and error codes pass through as heard (user decision).
- Excluding or editing transcript lines before sending (user decision: send everything transcribed).
- Cloud speech services, screenshots, typed messages to Claude.

**Anti-goals (a failure even if it works)**
- Any Claude call the engineer can't see happening.
- Partial, still-changing words being sent to Claude repeatedly (burns subscription limits).
- An invented line reaching Claude.
- The transcript falling seconds behind the conversation again.

## 3. Constraints (unchanged from the base design)

- Claude only through the Claude Code CLI on the subscription. Haiku for answers, Sonnet at most (Think deeper and the report).
  Keep tokens minimal.
- Everything audio-related runs locally on the target Windows 10 laptop's CPU. Client audio never leaves the machine.
- `onnxruntime<1.21` is pinned because newer builds fail to load on the target machine. Any new engine must load there.
- Two channels: the loopback device is the client, the microphone is the engineer.

## 4. Approaches considered

| | Approach | Verdict |
|---|---|---|
| **A** | **Local streaming speech model** (sherpa-onnx streaming recognizer, one stream per channel). | **Chosen by the user.** Words in about 0.5 s, free, private. Accuracy and speed on the laptop must be proven first (§6). |
| B | Keep Whisper and re-transcribe the growing sentence every second ("fake streaming"). | Rejected. Triples load on a CPU that already falls behind, and the invented-text problem stays. |
| C | Cloud streaming speech service (Deepgram, AssemblyAI, Azure). | Rejected. Per-minute fee, API key, and client audio leaves the machine. Kept as the fallback if A fails the test. |

## 5. Design

### 5.1 Live transcription — replaces `stt/` Whisper path and the VAD segmenter

- New `stt/streaming.py` wraps a sherpa-onnx `OnlineRecognizer`. The pipeline runs **one thread and one recognizer stream per
  channel**, so the client and the engineer are decoded in parallel. This removes the single shared worker and the cross-channel
  "hold until the other channel catches up" ordering.
- Each channel emits two event kinds:
  - **partial**: the in-progress line's current text. It changes as words arrive.
  - **final**: the line is finished. This is decided by the recognizer's built-in endpoint rule: trailing silence after speech.
    Start at about 1.0 s, configurable. That is longer than today's 0.6 s, so short thinking pauses stop splitting a thought.
- Only **finals** become `Segment`s in the call session, `transcript.jsonl`, the report and Claude's input. Partials are display
  only, except for the Answer snapshot in §5.3.
- **No prompt hint.** `config/vocabulary.txt` is no longer passed to any model and is deleted.
- Model: chosen by the test in §6 from two candidates:
  - a small sherpa-onnx streaming Zipformer English model
  - `sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8` (NVIDIA)

  The model is downloaded on first run into `%APPDATA%/OnCallCopilot/models`, as Whisper is today.
- **Whisper (OpenVINO and faster-whisper) is removed** once the test picks a winner. *Designer's call:* this cuts two heavy
  dependencies and the build size, and it removes the source of the invented lines. If the streaming model can't load, the panel
  shows a red "Speech model unavailable" message with the fix, the same way it reports a missing Claude CLI.

### 5.2 Junk guard — new `stt/junk.py`, pure functions

Every final passes the guard before it is shown as final, stored, or sent. Partials skip the guard for speed; a partial that
fails it simply never turns solid.

- Drop finals that are empty, only punctuation, or a single filler token produced from noise.
- Collapse runaway repeats: the same word or phrase three or more times in a row is kept once.
- Drop a final when no voice activity was detected in its audio. *Designer's call:* keep Silero VAD alongside the recognizer only
  as this check. The builder may drop it if the test shows the chosen model emits nothing on silence.
- The existing echo filter (`audio/echo.py`) still runs on **engineer finals** against recent client finals, for engineers on
  speakers rather than a headset. Engineer partials are not echo-checked, so an echoed partial may show briefly and then disappear.
  Acceptable for phase 1.
- Every dropped line is logged at INFO with the reason (`dropped junk: repeat`, `dropped echo`), so a bad call can be diagnosed
  from `oncall.log`.

### 5.3 Answer flow — `brain/live.py`

- New setting `gates.auto_answer: false`. When false, `LiveGuide.tick()` never fires on its own. The existing `TurnGate` code
  stays for a later Auto Answer phase.
- **Answer** (button, or the existing Ctrl+Shift+Space hotkey) sends one turn containing:
  - every final line not yet sent, in time order
  - a snapshot of any line still in progress, marked `(still speaking)`. This is the only time a partial goes to Claude.
  - the existing extras: knowledge-base snippets, a `[DEEP]` line if any, and `[HELP]`

  If nothing is new, the turn is just `[HELP]`, and Claude gives its best next step from what it already has.
- Claude's persistent session already holds every earlier line, so it always sees the complete conversation, and each press costs
  about the same. Rotation and seeds are unchanged.
- **Every Claude call is visible and user-initiated**, with two exceptions that exist today and stay:
  - the pre-warm at call start. The strip shows "Connecting to Claude" with the spinner.
  - the end-of-call report, which shows a spinner in the post-call view.
- Haiku's `needs_deeper: true` **no longer launches Sonnet automatically**. It lights a "Claude suggests: Think deeper" hint on the
  Think deeper button. Think deeper runs only when pressed.
- While a call is running, the Answer button is disabled and reads "Asking Claude…". Presses during a running call are ignored,
  not queued.

### 5.4 Dashboard — layout B (`ui/web/*`, `ui/model.py`)

Mockup: `.superpowers/brainstorm/1855-1795826915/content/dashboard-b-v2.html`.

- **Window:** wide, about 900 px, resizable, always on top (existing setting). Post-call view unchanged.
- **Status strip (top):**
  - health dot
  - **Listening** with a level meter per channel (Client, You)
  - **Transcribing live**: green while running, amber "Transcription behind by N s" when finals lag more than 2 s
  - **Claude state**: idle · spinner + "Asking Claude · Haiku · 1.2s" (live counter) · "Answered in 1.4 s" · red "Claude didn't
    answer — retrying" or "Guidance paused" (existing pause message)
  - call timer and End call
- **Left column: live transcript.**
  - `C:` and `E:` lines in two colours
  - partials in grey italics, turning solid when final
  - lines already sent to Claude dimmed; lines not yet sent marked with a yellow bar
  - auto-scrolls unless the engineer has scrolled up
- **Right column:**
  - **Say this** card and **Next** line (existing content). While a call runs, the old answer dims and a spinner sits on the card.
  - **What Claude saw:** the exact turn text of the last (or current) request. Includes the lines, KB snippet ids, any
    `[DEEP]`/`[HELP]` marker, and the seed text on a rotated turn, plus a footer: model · input and cached tokens · output tokens ·
    wall time (from the `CallResult` usage), and "+ system prompt (profile, playbooks), cached".
  - **Answer (Ctrl+Shift+Space)** button. It replaces "Help me".
  - **More ▾:** the existing drawer contents (other questions, troubleshooting steps, facts, Think deeper).
- **Spinner rule:** whenever any Claude call is in flight (pre-warm, Answer, Think deeper, report), a spinner and a running
  timer are visible in the strip and on the control that started it.

### 5.5 Configuration changes

```yaml
stt:
  backend: sherpa_streaming
  model: <winner of §6>
  endpoint_silence_s: 1.0     # trailing silence that ends a line
gates:
  auto_answer: false
ui:
  width: 900
```

Removed: `stt.device`, `stt.fallback_device`, `vad.silence_ms`, `vad.max_utterance_ms` (`vad.threshold` stays if VAD is kept per
§5.2), and `config/vocabulary.txt`.

## 6. First step: speech model test (spike, throwaway)

Before building, prove approach A on the target laptop.

1. Record one sample call with `audio.keep_audio: true`, both channels: about 3 minutes, including product names, error codes
   like "ERR_SYNC_TIMEOUT" and "403", natural pauses, and silent stretches.
2. Run the recording through both candidate models and through today's Whisper, using a throwaway script.
3. Measure:
   - delay from a word being spoken to it appearing
   - CPU load with both channels running
   - whether it keeps up over the whole call
   - invented lines on silence
   - accuracy, judged by reading against what was said, with attention to product terms and error codes
4. **Pass:** words within about 1 s, keeps up with both channels for the whole call, no invented lines, and accuracy at least as
   good as Whisper's on the client channel. Also confirm the sherpa-onnx wheel loads next to the pinned `onnxruntime<1.21`.
5. Results go back to the user with a recommendation. If neither model passes, bring approach C back to the user. Don't start
   building.

## 7. What changes in the code (for planning)

- `audio/pipeline.py`: rewritten around per-channel streaming threads and partial/final events. Capture (`audio/capture.py`) is
  unchanged.
- `audio/vad.py`: the `Segmenter` goes away. `SileroDetector` stays only if kept for the junk guard.
- `stt/`:
  - added: `streaming.py`, `junk.py`
  - model acquisition adapted for the sherpa model
  - removed: `openvino_whisper.py`, `faster_whisper.py`, the VC-runtime preload (only if nothing else needs it; check packaging)
- `brain/live.py`: `auto_answer` switch, Answer turn with the partial snapshot, `needs_deeper` becomes a hint, and the exact
  turn text is exposed for "What Claude saw".
- `app.py`:
  - wire partial events to the UI model
  - Answer replaces Help me
  - Claude-call lifecycle events (started / finished / failed, with model and timing) go to the UI model for every call type
- `ui/model.py`, `ui/bridge.py`, `ui/web/*`: layout B, status strip, spinners, transcript states, What Claude saw.
- `replay/cli.py`: drive the new pipeline from WAV files. Replay must also exercise Answer presses at scripted times.
- Tests:
  - junk guard
  - partial-to-final behaviour
  - Answer turn contents (unsent finals + snapshot; `[HELP]` when empty)
  - `auto_answer: false` never auto-fires
  - spinner/lifecycle states in the view model
- `pyproject.toml` and `oncall_copilot.spec`: add `sherpa-onnx`; remove `openvino-genai` and `faster-whisper` after §6.
- README: first-run model download text, tuning files list.

## 8. Calls made by the designer (check these)

1. Whisper is removed entirely rather than kept as a fallback (§5.1).
2. Silero VAD is kept only as a "was there any voice?" check for the junk guard (§5.2).
3. The line-end pause starts at 1.0 s instead of 0.6 s (§5.1).
4. One Answer press includes a snapshot of the sentence still being spoken (§5.3).
5. Haiku's "needs deeper" becomes a hint instead of an automatic Sonnet call (§5.3).
6. The pre-warm call at call start stays, shown with the spinner (§5.3).
7. Answer presses during a running Claude call are ignored, not queued (§5.3).
8. Help me is renamed Answer. The hotkey is unchanged.

## 9. Left to the builder

- Exact sherpa-onnx recognizer settings (decoding method, endpoint rule values beyond trailing silence, thread counts).
- How partial updates are throttled to the UI (target: at most about 5 updates per second per channel).
- Colours, spacing and spinner style, within the mockup's look.
- Token count display format.
