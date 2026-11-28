# Live transcription and dashboard (phase 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace Whisper's wait-then-transcribe path with a local streaming recogniser, so words show while they are spoken. Call
Claude only when the engineer presses Answer. Show everything on a wide dashboard: live transcript, status strip, a spinner for
every Claude call, and the exact text Claude was sent.

**Architecture:** Each audio channel runs one thread that feeds a sherpa-onnx online stream. It emits partial and final events.
Finals pass a junk guard and the echo filter, then become `Segment`s. Partials are display only, except a snapshot sent on Answer.
`LiveGuide` stops auto-firing (`gates.auto_answer: false`). It sends one turn per Answer press and reports every Claude call as a
`ClaudeActivity` start/end event. The panel model turns those events into the spinner and "What Claude saw".

**Tech Stack:** Python 3.11, sherpa-onnx (`OnlineRecognizer`), Silero VAD on onnxruntime<1.21, pywebview + vanilla JS, pytest,
Node for the JS harness tests.

**Spec:** `docs/superpowers/specs/2026-11-27-live-dashboard-design.md`

## Global Constraints

- **Claude access:** only through the Claude Code CLI on the subscription. Stage models stay `haiku` (live, ping) and `sonnet`
  (deep, report). The config validator already rejects anything else.
- **onnxruntime:** keep `onnxruntime<1.21` pinned. `sherpa-onnx` must import and run in the same process (verified in Task 1).
- **Local only:** all audio stays local; no network at call time. The model download happens once, on first run, into
  `%APPDATA%/OnCallCopilot/models/<model>`.
- **No prompt hint or glossary:** nothing biases or rewrites the recogniser's text. `config/vocabulary.txt` is deleted.
- **Partials never go to Claude** except the Answer snapshot, which is suffixed exactly ` (still speaking)`.
- **Every Claude call is visible:** a spinner and a running timer show while it is in flight.
- **Values:**
  - `stt.endpoint_silence_s` = 1.0
  - `stt.max_line_s` = 20.0
  - lag warning when lag > 2.0 s
  - partial UI updates at most 5 per second per channel (≥ 200 ms apart)
  - `ui.width` = 900
- **Exact copy:**
  - `Listening` · `Transcribing live` · `Transcription behind by {n} s` (n rounded to whole seconds)
  - `Connecting to Claude` · `Asking Claude · {Model} · {s.s}s` · `Answered in {s.s} s` · `Claude didn't answer`
  - `Answer (Ctrl+Shift+Space)` · busy button `Asking Claude…`
  - `Claude suggests: Think deeper` · `Speech model unavailable` · `What Claude saw`

  `{Model}` is the stage model with its first letter capitalised (`Haiku`, `Sonnet`).
- **Kind names:** Claude activity kinds are exactly `connect`, `answer`, `deep`.

## Review Focus

1. **Engineer on laptop speakers:** the client's voice leaks into the mic, while the client's own line is still a partial. The
   engineer's echoed final must be dropped, not sent as an `E:` line. *Test in Task 4.*
2. **A Claude call fails or times out:** the spinner must stop, the strip must show `Claude didn't answer`, and Answer must work
   again. *Test in Task 6.*
3. **End call pressed while an Answer is in flight:** the spinner clears, and the late answer never appears on the post-call or the
   next call's screen. *Test in Task 6.*
4. **Audio device changes mid-sentence:** the grey partial must not stay stuck on screen. The stream is flushed: what it had
   becomes a final or is dropped, and speaking goes false. *Test in Task 4.*
5. **Answer pressed while the start-of-call connect is still running, or before anyone has spoken:** the press is ignored while
   busy (button disabled). With nothing new, a turn of just `[HELP]` is sent. *Test in Task 5.*

---

### Task 1: Speech model test (spike, ends at a user checkpoint)

Throwaway measurement on the target laptop. No product code changes. **Stop after Step 5 and report to the user; do not start
Task 2 until they pick a model.**

**Files:**
- Create: `scripts/spike_stt.py` (throwaway)
- Create: `docs/superpowers/spikes/2026-11-27-stt-spike.md` (results)

- [ ] **Step 1: Record a sample call.**
  1. Set `audio.keep_audio: true` in `config/settings.yaml`.
  2. Ask the user to do a roughly 3-minute test call with both channels: product names, "ERR_SYNC_TIMEOUT", "error code 403",
     natural pauses, and two silent stretches of 10 s or more.
  3. Confirm that `client.wav` and `engineer.wav` exist in the newest `%APPDATA%/OnCallCopilot/calls/<id>/`.
  4. Revert `keep_audio`.

- [ ] **Step 2: Install the candidates into the venv.**
  1. Run `.venv/Scripts/python -m pip install sherpa-onnx`.
  2. Download both archives from `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/<name>.tar.bz2`. Check the
     exact names on the releases page:
     - a small streaming Zipformer English model (e.g. `sherpa-onnx-streaming-zipformer-en-2023-06-26`)
     - `sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25`
  3. Verify that onnxruntime still loads:

     ```
     python -c "import onnxruntime, sherpa_onnx; from oncall_copilot.audio.vad import SileroDetector; SileroDetector()"
     ```

     Expected: no error.

- [ ] **Step 3: Write `scripts/spike_stt.py <call-dir> <model-dir>...`.**

  For each model:
  - **Real-time feed:** one `OnlineRecognizer` (endpoint rule 2 = 1.0 s) and one stream per WAV. Feed both WAVs on two threads in
    100 ms chunks, paced at real time.
  - **First-word delay:** wall time of a line's first non-empty partial minus the audio time where that line's speech started.
    Get the speech start from Silero on the same chunk.
  - **Line-end delay:** wall time of the final minus the audio time of the endpoint.
  - **CPU:** `time.process_time()` delta divided by the wall delta.
  - **Keeping up:** whether both threads finished within 5 s of the audio length.
  - **Invented lines:** any final inside the two silent stretches.
  - **Transcripts:** every final, with channel and timestamp.

  Also run today's Whisper (`oncall_copilot.stt.make_transcriber`) on the same WAVs through the existing `replay.transcribe_wavs`
  for an accuracy baseline. Write one markdown file: a metrics table, then the transcripts side by side.

- [ ] **Step 4: Run it and save the results.**

  Run `.venv/Scripts/python scripts/spike_stt.py <call-dir> <zipformer-dir> <nemotron-dir> > docs/superpowers/spikes/2026-11-27-stt-spike.md`.

  Expected: a table with one row per model.

- [ ] **Step 5: Checkpoint.**
  1. Judge accuracy by reading against the recording. Look at product terms and error codes.
  2. Pass bar from spec §6: first words within about 1 s, keeps up on both channels, no invented lines, and client-channel
     accuracy at least as good as Whisper.
  3. Commit the script and the results:

     ```bash
     git add scripts/spike_stt.py docs/superpowers/spikes/2026-11-27-stt-spike.md
     git commit -m "spike: streaming speech model comparison on the target laptop"
     ```

  4. Report to the user with a recommendation and wait.

     - **If neither model passes:** stop. Approach C goes back to the user.
     - **Otherwise:** the chosen archive name becomes `<MODEL>` in Task 2. Also record whether two streams can share one
       `OnlineRecognizer` safely from two threads (default answer if untested: guard `decode_stream` with a lock).

---

### Task 2: Streaming speech engine, model download, settings

**Files:**
- Modify: `src/oncall_copilot/stt/base.py` (replace `Transcriber`)
- Create: `src/oncall_copilot/stt/sherpa_streaming.py`
- Modify: `src/oncall_copilot/stt/acquire.py` (rewrite for sherpa archives)
- Modify: `src/oncall_copilot/stt/__init__.py`
- Modify: `src/oncall_copilot/config.py` (`SttCfg`, `VadCfg`, `GatesCfg`, `UiCfg`; delete `load_vocabulary`)
- Modify: `config/settings.yaml`
- Modify: `pyproject.toml` (add `sherpa-onnx`)
- Test: `tests/stt/test_acquire.py`, `tests/stt/test_sherpa.py`, `tests/test_config.py`

**Interfaces:**
- Produces (`stt/base.py`):

  ```python
  @dataclass(frozen=True)
  class SpeechEvent:
      kind: Literal["partial", "final"]
      text: str
      start: float   # source time of the line's first speech
      end: float     # source time of the last audio fed when emitted

  class SpeechStream(Protocol):
      def accept(self, pcm: np.ndarray, t: float) -> list[SpeechEvent]: ...  # float32 mono 16 kHz, t = frame start
      def flush(self) -> list[SpeechEvent]: ...  # finalize an in-progress line (end of source / device error)

  class SpeechEngine(Protocol):
      def new_stream(self) -> SpeechStream: ...
  ```

- Produces (`stt/__init__.py`):
  - `model_dir(s: Settings) -> Path`, which is `data_dir/models/<s.stt.model>`
  - `ensure_speech_model(s: Settings, fetch: Callable[[str, Path], Path] = acquire_sherpa_model) -> Path`
  - `make_engine(s: Settings) -> SpeechEngine`
- Produces (`stt/acquire.py`):
  - `is_ready(dest: Path) -> bool`
  - `model_files(dest: Path) -> dict[str, Path]` with keys `encoder`, `decoder`, `joiner`, `tokens`
  - `acquire_sherpa_model(name: str, dest: Path, download: Callable[[str, Path], None] = _download) -> Path`
  - `RELEASE_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{name}.tar.bz2"`
- Produces (`config.py`):
  - `SttCfg(backend: Literal["sherpa_streaming"] = "sherpa_streaming", model: str = "<MODEL>", endpoint_silence_s: float = 1.0, max_line_s: float = 20.0, num_threads: int = 2)`
  - `VadCfg(threshold: float = 0.5)`
  - `GatesCfg` gains `auto_answer: bool = False`
  - `UiCfg.width` default `900`

- [ ] **Step 1: Write the failing tests.**

```python
# tests/stt/test_acquire.py
def test_model_files_prefers_int8(tmp_path):
    for n in ("encoder.onnx", "encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx", "joiner.onnx", "tokens.txt"):
        (tmp_path / n).write_bytes(b"x")
    f = model_files(tmp_path)
    assert f["encoder"].name == "encoder.int8.onnx" and f["joiner"].name == "joiner.int8.onnx"
    assert f["decoder"].name == "decoder.onnx" and f["tokens"].name == "tokens.txt"
    assert is_ready(tmp_path)

def test_acquire_downloads_extracts_and_flattens(tmp_path):
    # fake download writes a .tar.bz2 whose single top folder is <name>/ holding the four files
    dest = acquire_sherpa_model("m1", tmp_path / "m1", download=fake_tar_download)
    assert is_ready(dest) and not (dest / "m1").exists()
    assert fake_tar_download.urls == [RELEASE_URL.format(name="m1")]

def test_acquire_skips_download_when_ready(tmp_path): ...  # download never called
def test_acquire_raises_runtimeerror_when_archive_incomplete(tmp_path): ...

# tests/stt/test_sherpa.py  (skipped unless the model dir from Task 1 exists)
@pytest.mark.slow
def test_streams_partials_then_one_final_on_fixture():
    eng = SherpaEngine(MODEL_DIR, endpoint_silence_s=1.0, max_line_s=20.0)
    st = eng.new_stream()
    events = feed_in_100ms_chunks(st, "tests/fixtures/speech_16k.wav") + feed_silence(st, 2.0)
    kinds = [e.kind for e in events]
    assert "partial" in kinds and kinds.count("final") >= 1
    assert all(e.text == e.text.strip() and e.text for e in events)
    assert not any(e.text.isupper() and len(e.text) > 3 for e in events)  # all-caps output is sentence-cased

def test_flush_turns_partial_into_final(): ...  # feed half the fixture, flush() -> one final, then a further flush() -> []

# tests/test_config.py
def test_defaults_for_streaming_and_manual_answer(): # stt.backend, endpoint_silence_s == 1.0, max_line_s == 20.0,
                                                     # gates.auto_answer is False, ui.width == 900
def test_old_whisper_keys_rejected(): # stt.device present -> ValidationError
```

- [ ] **Step 2: Run them and confirm they fail.**

  Run `.venv/Scripts/python -m pytest tests/stt tests/test_config.py -v`.

  Expected: ImportError / AttributeError on `model_files`, `SherpaEngine`, `auto_answer`.

- [ ] **Step 3: Implement.**
  - **`SherpaEngine(model_dir: Path, endpoint_silence_s: float, max_line_s: float, num_threads: int = 2)`**
    - Build one recogniser with `sherpa_onnx.OnlineRecognizer.from_transducer(...)` from `model_files`:
      - `enable_endpoint_detection=True`
      - `rule1_min_trailing_silence=2.4`
      - `rule2_min_trailing_silence=endpoint_silence_s`
      - `rule3_min_utterance_length=max_line_s`
      - `decoding_method="greedy_search"`, `provider="cpu"`
    - If Task 1 found that sharing is unsafe, guard decode calls with a `threading.Lock`.
  - **`SherpaStream.accept`**
    - Feed the samples, decode while ready, read the text.
    - Emit a `partial` when the stripped text changes and is non-empty. Record `start` at the first non-empty text.
    - On `is_endpoint`, emit a `final` if there is text, then `reset`.
    - Sentence-case all-caps output: `t.lower()`, first letter upper.
  - **`ensure_speech_model`:** `fetch(s.stt.model, model_dir(s))` only when `not is_ready`.
  - **Extraction:** use `tarfile` with `filter="data"`.
  - **Remove:** delete `load_vocabulary` and `config/vocabulary.txt`. In `config/settings.yaml`:
    - remove `stt.device` and `stt.fallback_device`
    - remove `vad.silence_ms` and `vad.max_utterance_ms`
    - add the new keys with the values above
  - **`pyproject.toml`:** add `"sherpa-onnx"`. The Whisper dependencies are removed in Task 9.

- [ ] **Step 4: Run them and confirm they pass.**

  Run `.venv/Scripts/python -m pytest tests/stt tests/test_config.py -v -m "not live"`.

  Expected: PASS (the sherpa tests PASS on the dev machine with the model present, otherwise SKIPPED).

- [ ] **Step 5: Commit.**

  `git commit -m "feat(stt): streaming sherpa-onnx engine, model download, streaming settings"`

  (Old pipeline tests that import `Transcriber` may now fail. Task 4 replaces them. Mark them `xfail(reason="replaced in Task 4")`
  in this commit so the suite stays green.)

---

### Task 3: Junk guard

**Files:**
- Create: `src/oncall_copilot/stt/junk.py`
- Test: `tests/stt/test_junk.py`

**Interfaces:**
- Produces:
  - `collapse_repeats(text: str, min_run: int = 3) -> str`
  - `clean_final(text: str, had_voice: bool) -> tuple[str | None, str]`

    Returns `(cleaned, "")` when the line is kept, or `(None, reason)` with reason one of `"empty"`, `"filler"`, `"no_voice"`.
  - `FILLERS = frozenset({"um", "uh", "uhm", "hmm", "mm", "mhm", "ah", "er", "erm"})`

- [ ] **Step 1: Write the failing tests.**

```python
def test_collapses_runaway_phrase_repeat():
    s = ", ".join(["ERR.SYNC.TIMEOUT"] * 50)
    assert collapse_repeats(s) == "ERR.SYNC.TIMEOUT"

def test_collapses_multiword_repeat_and_keeps_rest():
    assert collapse_repeats("it says sync policy sync policy sync policy now") == "it says sync policy now"

def test_two_repeats_are_kept():
    assert collapse_repeats("very very good") == "very very good"

def test_buzzwords_pass_untouched():
    assert clean_final("ExampleProduct shows ERR_SYNC_TIMEOUT", True) == ("ExampleProduct shows ERR_SYNC_TIMEOUT", "")

@pytest.mark.parametrize("text,reason", [("", "empty"), (" ... ", "empty"), ("Um.", "filler"), ("hmm", "filler")])
def test_drops(text, reason):
    assert clean_final(text, True) == (None, reason)

def test_no_voice_drops_even_real_words():
    assert clean_final("Thank you very much, see you again soon!", False) == (None, "no_voice")

def test_okay_is_not_a_filler():
    assert clean_final("Okay.", True) == ("Okay.", "")
```

- [ ] **Step 2: Run them and confirm they fail.**

  Run `.venv/Scripts/python -m pytest tests/stt/test_junk.py -v`.

  Expected: ImportError.

- [ ] **Step 3: Implement.**

  `collapse_repeats` algorithm:
  1. Tokenise on whitespace.
  2. Compare tokens on a normalised key (lowercase, punctuation stripped).
  3. For n from 8 down to 1, scan left to right. Wherever the same n-token key sequence repeats `min_run` or more times in a row,
     keep only the first occurrence's original tokens.
  4. Join with single spaces and strip trailing commas.

  `clean_final` order: `no_voice`, then `empty` (no `\w` characters), then `filler` (exactly one token whose key is in `FILLERS`),
  then `collapse_repeats`.

- [ ] **Step 4: Run them and confirm they pass.**

  Run `.venv/Scripts/python -m pytest tests/stt/test_junk.py -v`.

  Expected: PASS.

- [ ] **Step 5: Commit.**

  `git commit -m "feat(stt): junk guard for finals (silence lines, fillers, runaway repeats)"`

---

### Task 4: Live pipeline (per-channel streaming)

**Files:**
- Modify: `src/oncall_copilot/audio/pipeline.py` (rewrite; `TranscriptPipeline` becomes `LivePipeline`)
- Modify: `src/oncall_copilot/audio/vad.py` (delete `Segmenter` and `Utterance`; keep `SileroDetector` and `VoiceDetector`)
- Create: `tests/fakes/fake_speech.py`
- Modify: `tests/audio/test_pipeline.py`, delete `tests/audio/test_pipeline_ordering.py`, trim `tests/audio/test_vad.py` to the
  detector

**Interfaces:**
- Consumes:
  - `SpeechEngine`, `SpeechStream`, `SpeechEvent` (Task 2)
  - `clean_final` (Task 3)
  - `is_echo` (`audio/echo.py`, unchanged)
- Produces:

  ```python
  class LivePipeline:
      def __init__(self, sources: list[AudioSource], engine: SpeechEngine, *,
                   on_partial: Callable[[Speaker, str], None],      # "" clears the speaker's partial
                   on_segment: Callable[[Segment], None],
                   on_speaking: Callable[[Speaker, bool], None],
                   on_notice: Callable[[str], None],
                   on_lag: Callable[[float], None] = lambda s: None,
                   lag_now: Callable[[], float] | None = None,      # current source-time; None disables lag
                   detector_factory: Callable[[], VoiceDetector] | None = None,
                   retry_delay_s: float = 1.0,
                   clock: Callable[[], float] = time.monotonic): ...
      def start(self) -> None: ...
      def stop(self) -> None: ...
      def wait_until_done(self, timeout: float | None = None) -> None: ...
  DEVICE_NOTICE = "Audio device changed"   # unchanged
  PARTIAL_MIN_GAP_S = 0.2
  LAG_WARN_S = 2.0
  ```

- Produces (`tests/fakes/fake_speech.py`):
  - `ScriptedEngine(lines: dict[float, str])` maps a frame amplitude to a line's text. Its streams emit growing word-prefix
    partials while frames at that amplitude arrive, and one final after 0.5 s of zero frames.
  - `flush()` finalises.
  - Companion helper: `tone_wav(path, [(amp, seconds), ...])`.

- [ ] **Step 1: Write the failing tests** (WAV sources via `WavFileSource`, `ScriptedEngine`, an `EnergyDetector` that returns
  `abs(pcm).max() > 0.01`).

```python
def test_partials_then_one_final_segment_per_line(tmp_path): ...
    # client wav: 1.0 s amp 0.3 ("our sync client stopped"), 1 s silence
    # asserts: on_partial("client", ...) called with growing prefixes, then with ""; on_segment once with that text,
    #          speaker "client", start < end; on_speaking("client", True) then ("client", False)

def test_channels_run_in_parallel(tmp_path): ...
    # engineer wav's line ends before client wav's line; engineer segment emitted first (no cross-channel hold)

def test_junk_final_never_emitted_and_logged(tmp_path, caplog): ...
    # engine line text "um"; no on_segment; "dropped junk (filler)" in caplog

def test_final_without_voice_is_dropped(tmp_path): ...
    # detector always False -> no segment, reason no_voice

def test_engineer_echo_of_client_partial_dropped(tmp_path):        # Review Focus 1
    # client line "does that mean something about permissions" still partial (no silence after) while the
    # engineer stream finals the same words -> no engineer segment; "dropped echo" logged

def test_device_error_flushes_partial_and_clears_speaking(tmp_path):  # Review Focus 4
    # source raises OSError mid-line -> stream.flush() final emitted (or dropped by guard), on_partial(spk, "")
    # and on_speaking(spk, False) both called, on_notice(DEVICE_NOTICE) once

def test_partials_throttled_to_5_per_second(tmp_path): ...
    # fake clock; 20 partial changes within 1 s -> on_partial called <= 6 times, last partial text delivered

def test_lag_reported_when_over_threshold(): ...
    # lag_now returns source time 3.0 s ahead of fed frames -> on_lag(3.0) called; drops back -> on_lag(0.0)
```

- [ ] **Step 2: Run them and confirm they fail.**

  Run `.venv/Scripts/python -m pytest tests/audio -v`.

  Expected: ImportError on `LivePipeline`.

- [ ] **Step 3: Implement `LivePipeline`.** One thread per source, each with its own `engine.new_stream()` and detector.

  For each frame:
  1. Run the detector. Track "voice seen since line start".
  2. Pass the frame to `stream.accept`.
  3. For each **partial:** set speaking True on the first one of a line, and throttle `on_partial` (≥ `PARTIAL_MIN_GAP_S` apart,
     always deliver the latest text before a final).
  4. For each **final:**
     - `clean_final(text, voice_seen)`. On drop: `_log.info("dropped junk (%s): %r", reason, text)`.
     - For an engineer final, run `is_echo` against the recent client finals (30 s window, kept under a lock) plus the current
       client partial as a `Segment`. On drop: `_log.info("dropped echo: %r", text)`.
     - Emit `on_segment`, `on_partial(spk, "")` and `on_speaking(spk, False)`.
  5. **Lag:** `lag = lag_now() - frame_end`. Call `on_lag(round(lag, 1))` when `lag > LAG_WARN_S` changes state, and
     `on_lag(0.0)` when it recovers.

  Error and end handling:
  - **Source error:** the same recovery loop as today, but call `stream.flush()` first and handle its events as above.
  - **Source end:** `flush()`.

- [ ] **Step 4: Run them and confirm they pass.**

  Run `.venv/Scripts/python -m pytest tests/audio -v`.

  Expected: PASS.

- [ ] **Step 5: Commit.**

  `git commit -m "feat(audio): per-channel streaming pipeline with partials, junk guard and echo check"`

---

### Task 5: Manual Answer in LiveGuide, Claude activity events

**Files:**
- Create: `src/oncall_copilot/brain/activity.py`
- Modify: `src/oncall_copilot/brain/live.py`
- Modify: `src/oncall_copilot/brain/deep.py` (activity events)
- Test: `tests/brain/test_live_guide.py`, `tests/brain/test_deep.py`

**Interfaces:**
- Produces (`brain/activity.py`):

  ```python
  ActivityKind = Literal["connect", "answer", "deep"]
  @dataclass(frozen=True)
  class ClaudeActivity:
      kind: ActivityKind
      phase: Literal["start", "end"]
      model: str                 # stage model string, e.g. "haiku"
      sent: str = ""             # start: exact text sent (answer/deep); "" for connect
      ok: bool = True            # end only
      usage: Usage | None = None # end only (brain.claude_cli.Usage)
  STILL_SPEAKING = " (still speaking)"
  ```

- Produces (`LiveGuide`):
  - The constructor gains `on_activity: Callable[[ClaudeActivity], None] = lambda a: None`.
  - `answer_now(partials: Mapping[Speaker, str]) -> bool` replaces `help_now()`.
    - Returns False, with nothing queued, when ended, paused, or a turn is in flight.
    - Otherwise it synchronously takes all pending finals, adds one line per non-empty partial (`C:`/`E:` + text +
      `STILL_SPEAKING`), and queues a turn with `[HELP]`.
    - Partial lines are sent but never added to history.
  - `tick()` returns immediately when `s.gates.auto_answer` is False.
  - `busy` (property, bool): True while a turn or the connect is in flight.
- Produces (`DeepAnalyzer`): the constructor gains `on_activity: Callable[[ClaudeActivity], None] = lambda a: None`. `_run`
  emits start (sent = prompt) and end (ok, usage) for every call, including failed ones.

- [ ] **Step 1: Write the failing tests** (existing `FakeSession` / env fixtures in `tests/brain/test_live_guide.py`).

```python
def test_auto_answer_off_never_fires_on_tick():
    env = make_env(auto_answer=False); env.guide.on_segment(client("my sync is broken since this morning?"))
    for t in range(20): env.guide.tick(100.0 + t, False, False)
    env.guide.wait_idle(); assert env.session.sent == [PREWARM_ONLY]

def test_answer_sends_unsent_finals_and_partial_snapshot():
    env.guide.on_segment(client("There is a red icon")); env.guide.on_segment(eng("Okay let me check"))
    assert env.guide.answer_now({"client": "and it says sync", "engineer": ""}) is True
    env.guide.wait_idle(); msg = env.session.sent[-1]
    assert "C: There is a red icon\nE: Okay let me check\nC: and it says sync (still speaking)" in msg
    assert msg.rstrip().endswith("[HELP]")

def test_second_answer_sends_only_new_lines_and_no_old_partial(): ...
def test_answer_with_nothing_new_sends_only_help():                    # Review Focus 5
    env.guide.answer_now({}); env.guide.wait_idle(); assert env.session.sent[-1].strip() == "[HELP]"

def test_answer_ignored_while_busy():                                   # Review Focus 5
    env = make_env(slow_send=True); assert env.guide.answer_now({}) is True
    assert env.guide.busy and env.guide.answer_now({}) is False

def test_activity_events_for_connect_and_answer():
    kinds = [(a.kind, a.phase) for a in env.activity]
    assert kinds == [("connect", "start"), ("connect", "end"), ("answer", "start"), ("answer", "end")]
    start = env.activity[2]; assert start.model == "haiku" and start.sent == env.session.sent[-1]
    assert env.activity[3].ok and env.activity[3].usage is not None

def test_failed_answer_ends_with_ok_false_once():  # session fails twice then respawn fails
    assert [(a.kind, a.phase, a.ok) for a in env.activity][-1] == ("answer", "end", False)
    assert sum(a.phase == "end" and a.kind == "answer" for a in env.activity) == 1

# tests/brain/test_deep.py
def test_deep_emits_start_and_end_even_on_failure(): ...
```

  Delete `test_help_now_forces_turn_with_help_marker`. Update the existing gate-based tests to set `auto_answer=True` so they keep
  covering `TurnGate`.

- [ ] **Step 2: Run them and confirm they fail.**

  Run `.venv/Scripts/python -m pytest tests/brain -v`.

  Expected: FAIL / AttributeError on `answer_now`, `on_activity`.

- [ ] **Step 3: Implement.**

  `_turn_job` receives `new` and `partial_lines` from its caller; it no longer drains `_pending` itself. Both `tick` (auto path)
  and `answer_now` drain `_pending` synchronously under `_lock`.

  Emit `answer` start right before the first `_send`, with `sent=msg`. Emit `end` once, after the final retry or respawn outcome.
  `_begin` and `_recheck` emit `connect` start and end. `busy` is `_inflight or connecting`.

- [ ] **Step 4: Run them and confirm they pass.**

  Run `.venv/Scripts/python -m pytest tests/brain -v`.

  Expected: PASS.

- [ ] **Step 5: Commit.**

  `git commit -m "feat(brain): manual Answer turns with partial snapshot, Claude activity events"`

---

### Task 6: Panel model for the dashboard

**Files:**
- Modify: `src/oncall_copilot/ui/model.py`
- Test: `tests/ui/test_model.py`

**Interfaces:**
- Consumes: `ClaudeActivity` (Task 5), `Usage`.
- Produces (`PanelModel` new methods):
  - `set_partial(speaker: Speaker, text: str) -> None`
  - `transcript_len() -> int`
  - `mark_sent(n: int) -> None`: the first n transcript lines get `sent=True`
  - `claude_activity(a: ClaudeActivity) -> None`
  - `set_deeper_hint(on: bool) -> None`
  - `set_lag(seconds: float) -> None`
  - `set_speaking(speaker: Speaker, on: bool) -> None` replaces `set_engineer_speaking`. It keeps the `engineer_speaking`
    attribute for the quiet watch. It feeds the strip meters, which light while that side is speaking.
  - `add_segment(seg)` now also clears that speaker's partial.
- Produces (`to_view()` additions; top level):

  ```python
  "transcript": [{"speaker": str, "text": str, "sent": bool}],      # moved out of "drawer"
  "partials": {"client": str, "engineer": str},
  "speaking": {"client": bool, "engineer": bool},
  "claude": {"busy": [{"kind": str, "model": str, "elapsed_s": float}],   # oldest first
             "last": {"kind": str, "ok": bool, "wall_s": float} | None},
  "saw": {"text": str, "model": str, "input_tokens": int, "cached_tokens": int,
          "output_tokens": int, "wall_s": float} | None,
  "deeper_hint": bool,
  "lag_s": float,
  "post": {..., "writing": bool},     # True while the summary is WRITING_REPORT
  ```

  - `saw` is set on an `answer` or `deep` start (text = `sent`, token fields 0). The matching end fills it in:
    - `input_tokens` = `input_tokens + cache_read + cache_creation`
    - `cached_tokens` = `cache_read`
    - `output_tokens` from usage
  - A `deep` start clears `deeper_hint`.
- Behaviour change (designer's call, from the manual-Answer design): guidance updates are **no longer held while the engineer
  speaks**. `apply_guidance` and `apply_deep` show at once, because the engineer asked for them.

- [ ] **Step 1: Write the failing tests** (fake clock).

```python
def test_partial_shown_then_cleared_by_final():
    m.set_partial("client", "there is a"); assert m.to_view()["partials"]["client"] == "there is a"
    m.add_segment(Segment("client", 0, 1, "There is a red icon")); v = m.to_view()
    assert v["partials"]["client"] == "" and v["transcript"][-1] == {"speaker": "client", "text": "There is a red icon", "sent": False}

def test_mark_sent_marks_prefix_only(): ...
def test_answer_start_shows_busy_and_saw_text():
    m.claude_activity(ClaudeActivity("answer", "start", "haiku", sent="C: hi\n[HELP]")); clock.t += 1.2
    v = m.to_view(); assert v["claude"]["busy"] == [{"kind": "answer", "model": "haiku", "elapsed_s": 1.2}]
    assert v["saw"]["text"] == "C: hi\n[HELP]" and v["saw"]["input_tokens"] == 0

def test_answer_end_fills_tokens_and_last():
    ... Usage(input_tokens=2, cache_read=3000, cache_creation=400, output_tokens=180, wall_ms=1400)
    v = m.to_view(); assert v["claude"]["busy"] == [] and v["claude"]["last"] == {"kind": "answer", "ok": True, "wall_s": 1.4}
    assert (v["saw"]["input_tokens"], v["saw"]["cached_tokens"], v["saw"]["output_tokens"]) == (3402, 3000, 180)

def test_failed_call_stops_spinner_and_reports_error():                 # Review Focus 2
    start then end ok=False -> busy == [], last["ok"] is False

def test_end_call_clears_spinner_and_late_end_ignored():                # Review Focus 3
    answer start; m.show_post_call(); late end + late apply_guidance -> claude busy [] and last None, say == ""

def test_deep_start_clears_deeper_hint(): ...
def test_guidance_not_held_while_engineer_speaks(): ...
def test_post_writing_flag(): ...
```

- [ ] **Step 2: Run them and confirm they fail.**

  Run `.venv/Scripts/python -m pytest tests/ui/test_model.py -v`.

  Expected: FAIL.

- [ ] **Step 3: Implement** in `ui/model.py`. Activity end events are ignored when `mode != "live"`. `start_call`,
  `show_post_call` and `end_call` reset partials, `claude`, `saw`, `deeper_hint` and `lag_s`. Remove `transcript` from the
  `drawer` dict.

- [ ] **Step 4: Run them and confirm they pass.**

  Run `.venv/Scripts/python -m pytest tests/ui/test_model.py -v`.

  Expected: PASS.

- [ ] **Step 5: Commit.**

  `git commit -m "feat(ui): panel model for live transcript states, Claude activity and what Claude saw"`

---

### Task 7: App wiring

**Files:**
- Modify: `src/oncall_copilot/app.py`
- Modify: `src/oncall_copilot/ui/bridge.py` (`PanelApi.help_now` becomes `answer`)
- Modify: `src/oncall_copilot/__main__.py`
- Test: `tests/test_app_guidance.py`, `tests/test_app_lifecycle.py`, `tests/test_first_run.py`, `tests/ui/test_bridge.py`

**Interfaces:**
- Consumes:
  - `LivePipeline` (Task 4)
  - `make_engine`, `ensure_speech_model`, `model_dir`, `is_ready` (Task 2)
  - `LiveGuide.answer_now` and `on_activity`, `DeepAnalyzer(on_activity=)` (Task 5)
  - the Task 6 model methods
- Produces (`App`):
  - The constructor replaces these parameters:
    - `transcriber_factory` becomes `engine_factory: Callable[[Settings], SpeechEngine] = make_engine`
    - `model_export` becomes `model_fetch: Callable[[str, Path], Path] | None`
    - `vocab_hint` is removed
  - `answer_now() -> None` replaces `help_now()`. Under a new `_seg_lock`: `n = model.transcript_len()`; if
    `guide.answer_now(dict(self._partials))`, then `model.mark_sent(n)`.
  - `_on_segment` runs the store append, `model.add_segment` and `guide.on_segment` under `_seg_lock`, and clears
    `self._partials[seg.speaker]`.
  - Haiku `needs_deeper` calls `model.set_deeper_hint(True)`. It no longer calls `_request_deep`.
  - `_on_activity(gen: int, a: ClaudeActivity)` forwards to `model.claude_activity` only when `gen == self._call_gen`.
  - Pipeline wiring:
    - `on_partial`: store the text in `self._partials` and call `model.set_partial`
    - `on_lag=model.set_lag`
    - `lag_now=lambda: time.monotonic() - _T0`
    - `detector_factory=self._detector_factory`
    - `_on_speaking` calls `model.set_speaking(speaker, flag)` for both sides. `_client_speaking` stays for the quiet watch.
  - Remove `SPEECH_FALLBACK` and the faster-whisper fallback branch. When the engine fails to load, the cue is
    `Speech model unavailable`.
- Produces (`PanelApi`): `answer()` replaces `help_now()`. The hotkey is registered to `app.answer_now`.

- [ ] **Step 1: Write the failing tests** (swap `FakeTranscriber`/`EnergyDetector` for `ScriptedEngine` / `EnergyDetector` from
  Task 4).

```python
def test_answer_marks_lines_sent_and_queues_turn(tmp_path):
    env = Env(tmp_path, client_text="our sync stopped this morning"); env.run_until_final()
    env.app.answer_now(); env.app._guide.wait_idle()
    v = env.app.model.to_view(); assert all(l["sent"] for l in v["transcript"])
    assert "C: our sync stopped this morning" in env.session.sent[-1]

def test_partial_reaches_view_and_answer_snapshot(tmp_path): ...
def test_needs_deeper_sets_hint_without_sonnet_call(tmp_path): ...   # reply needs_deeper:true -> deeper_hint True, no deep one_shot
def test_activity_from_previous_call_ignored(tmp_path): ...           # stale gen -> model.claude unchanged
def test_engine_load_failure_shows_speech_unavailable(tmp_path): ...
def test_first_run_fetches_model_with_preparing_cue(tmp_path): ...    # adapt test_first_run.py to model_fetch
def test_bridge_answer_calls_app(): ...                                # test_bridge.py
```

  Rename or remove the `help_now` tests (`test_help_now_and_think_deeper_without_call_are_noops` becomes the
  `answer_now` equivalent).

- [ ] **Step 2: Run them and confirm they fail.**

  Run `.venv/Scripts/python -m pytest tests/test_app_guidance.py tests/test_app_lifecycle.py tests/test_first_run.py tests/ui/test_bridge.py -v`.

  Expected: FAIL.

- [ ] **Step 3: Implement** the wiring above. In `__main__.py`:
  - drop `load_vocabulary`
  - pass `model_fetch=acquire_sherpa_model`
  - register the hotkey on `app.answer_now`
  - pass `app.answer_now` to `PanelApi`

- [ ] **Step 4: Run the whole suite and confirm it passes.**

  Run `.venv/Scripts/python -m pytest -v`.

  Expected: PASS, except the replay tests, which are marked xfail until Task 9.

- [ ] **Step 5: Commit.**

  `git commit -m "feat(app): wire streaming pipeline, manual Answer, activity and deeper hint"`

---

### Task 8: Dashboard UI (layout B)

**Files:**
- Modify: `src/oncall_copilot/ui/web/index.html`, `app.js`, `styles.css`
- Modify: `src/oncall_copilot/ui/bridge.py` (window `resizable=True`; the width comes from settings, as today)
- Test: `tests/ui/test_web_js.py`

**Interfaces:**
- Consumes: the `to_view()` shape from Task 6, and `PanelApi.answer` from Task 7.
- Produces (DOM ids the tests rely on):

  | Area | Ids |
  |---|---|
  | Status strip | `strip-listen`, `meter-client`, `meter-engineer`, `strip-stt`, `strip-claude`, `spin-claude`, `timer`, `end` |
  | Transcript | `transcript` (rows `.line.client` / `.line.engineer`, plus `.sent` on sent lines and `.unsent` on the rest); `partial-client`, `partial-engineer` (`.partial` grey italic) |
  | Answer | `say`, `say-spin`, `next`, `kb` |
  | What Claude saw | `saw-text`, `saw-meta` |
  | Buttons | `answer`, `deeper`, `deeper-hint` |
  | Drawer | `more`, `drawer` (alt, troubleshooting, facts; the transcript is no longer in it) |
  | Post-call | `post-spin` |

  Mockup: `.superpowers/brainstorm/1855-1795826915/content/dashboard-b-v2.html`.

- [ ] **Step 1: Extend the harness and write the failing tests.**
  - Stub `replaceChildren(...kids)` stores `this.children = kids`.
  - Add `answer` and `think_deeper` to the fake api and record calls.

```python
def test_busy_answer_shows_spinner_label_and_disables_button(tmp_path):
    out = run(view(claude={"busy": [{"kind": "answer", "model": "haiku", "elapsed_s": 1.2}], "last": None}))
    assert out["strip-claude"] == "Asking Claude · Haiku · 1.2s" and out["spin-claude.hidden"] is False
    assert out["answer.disabled"] is True and out["answer"] == "Asking Claude…" and out["say-spin.hidden"] is False

def test_connect_label(tmp_path): ...            # kind connect -> "Connecting to Claude"
def test_answered_and_failed_labels(tmp_path): ... # last ok -> "Answered in 1.4 s"; ok False -> "Claude didn't answer"
def test_idle_answer_button_text(tmp_path): ...  # "Answer (Ctrl+Shift+Space)", enabled, spinner hidden
def test_transcript_rows_and_partials(tmp_path):
    # rows carry classes "line client sent" / "line engineer unsent"; partial-client text == view partial, hidden when ""
def test_lag_label(tmp_path): ...                # lag_s 3.4 -> strip-stt "Transcription behind by 3 s"; 0 -> "Transcribing live"
def test_saw_panel(tmp_path): ...                # saw-text == saw.text; saw-meta contains "Haiku", "3402 in", "3000 cached", "180 out", "1.4 s"
def test_deeper_hint_visible(tmp_path): ...      # "Claude suggests: Think deeper"
def test_meters_follow_speaking(tmp_path): ...   # speaking.client True -> meter-client has class "on"; engineer False -> no "on"
def test_answer_click_calls_api(tmp_path): ...
def test_post_writing_spinner(tmp_path): ...
```

  Keep `test_ticket_text_cleared_once_the_call_is_live` and `test_pending_report_text_is_neutral` passing.

- [ ] **Step 2: Run them and confirm they fail.**

  Run `.venv/Scripts/python -m pytest tests/ui/test_web_js.py -v`.

  Expected: FAIL.

- [ ] **Step 3: Implement** layout B per the mockup.

  - **Live timer:** JS keeps a local timer for busy elapsed time. Rebase on each render from `elapsed_s`, and tick every 100 ms so
    the label counts up between pushes.
  - **Auto-scroll:** the transcript auto-scrolls unless the user has scrolled up more than 30 px.
  - **Spinner:** CSS-only.
  - **Tooltip:** `answer` button title `Ctrl+Shift+Space`.

- [ ] **Step 4: Run them and confirm they pass**, then open the app manually.

  Run `.venv/Scripts/python -m pytest tests/ui -v`.

  Expected: PASS. Then run `.venv/Scripts/python -m oncall_copilot`, start a call, speak, and press Answer. Confirm:
  - grey words while speaking
  - the spinner with a counting timer
  - the "What Claude saw" text

- [ ] **Step 5: Commit.**

  `git commit -m "feat(ui): wide dashboard with live transcript, status strip, spinners and what Claude saw"`

---

### Task 9: Replay, Whisper removal, packaging, docs

**Files:**
- Modify: `src/oncall_copilot/replay/cli.py`, `tests/replay/test_replay.py`
- Delete:
  - `src/oncall_copilot/stt/openvino_whisper.py`, `src/oncall_copilot/stt/faster_whisper.py`
  - `scripts/export_whisper.py`
  - `tests/stt/test_factory.py` (replace with `test_make_engine_uses_model_dir`)
- Create: `src/oncall_copilot/_vcruntime.py` (moved `_preload_system_vc_runtime`)
- Modify: `src/oncall_copilot/__main__.py`, `packaging/entry.py`, `oncall_copilot.spec`, `pyproject.toml`, `README.md`,
  `docs/superpowers/followups.md`

**Interfaces:**
- Consumes: `LivePipeline`, `make_engine`, `LiveGuide.answer_now`.
- Produces:
  - `replay.cli.transcribe_wavs(client: Path, engineer: Path, s: Settings, engine: SpeechEngine | None = None) -> list[Segment]`
  - Replay presses Answer (`answer_now({})`) whenever `gate_from_settings(s.gates).ready(...)` would fire. The `TurnGate` acts as
    a simulated engineer, so replay still exercises turns with `auto_answer: false`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_transcribe_wavs_uses_streaming_engine(tmp_path): ...  # ScriptedEngine -> segments in time order per channel
def test_replay_presses_answer_when_gate_ready(tmp_path): ...    # script with 2 client questions -> 2 answer turns sent
def test_make_engine_uses_model_dir(tmp_path, monkeypatch): ...  # SherpaEngine constructed with model_dir(s) and stt values
def test_no_whisper_modules_left():
    assert importlib.util.find_spec("oncall_copilot.stt.openvino_whisper") is None
```

- [ ] **Step 2: Run them and confirm they fail.**

  Run `.venv/Scripts/python -m pytest tests/replay tests/stt -v`.

  Expected: FAIL.

- [ ] **Step 3: Implement.**
  - Update replay to the new pipeline and simulated Answer.
  - Delete the Whisper modules.
  - Move the VC-runtime preload into `_vcruntime.py`. Keep calling it first in `__main__` and `packaging/entry.py`.
  - `pyproject.toml`: remove `openvino-genai` and `faster-whisper`; keep `huggingface_hub` only if something still imports it,
    otherwise remove it.
  - `oncall_copilot.spec`: replace the openvino and faster_whisper collection entries with `sherpa_onnx`.
  - `README.md`:
    - first run downloads `<MODEL>` from the sherpa-onnx releases
    - tuning files list without `vocabulary.txt`
    - Answer button and hotkey
    - OpenVINO notes removed
  - `followups.md`: drop the Task 8 Whisper items and append any new deferred items.

- [ ] **Step 4: Run the full suite and a build smoke test.**
  1. Run `.venv/Scripts/python -m pytest -v`.

     Expected: all PASS, no xfail left from Tasks 2 and 7.
  2. Run `.venv/Scripts/python -m PyInstaller oncall_copilot.spec --noconfirm`, then `dist/oncall-copilot/oncall-copilot.exe health`.

     Expected: build succeeds; health prints GREEN.

- [ ] **Step 5: Commit.**

  `git commit -m "chore: replay on streaming pipeline, remove Whisper, update packaging and README"`
