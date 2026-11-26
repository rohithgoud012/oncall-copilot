# OnCall Copilot Skeleton Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the end-to-end skeleton of OnCall Copilot. That's a Windows side panel that transcribes both sides of a call locally, gives live Haiku guidance through the Claude CLI on the engineer's subscription, and writes a Sonnet end-of-call report.

**Architecture:** A Python core is split into `audio → stt → session → brain → ui`. Every Claude call goes through one module, `brain/claude_cli.py`:
- a persistent stream-json session for live guidance
- one-shot calls for deep analysis, the report and the health ping

The panel is a pywebview window rendering a pure-Python view model. A replay CLI drives the same pipeline headlessly for tuning.

**Tech Stack:** Python 3.11+, pytest, pydantic v2, PyYAML, PyAudioWPatch, numpy, soxr, silero-vad (ONNX), openvino-genai, faster-whisper, rank-bm25, pypdf, pywebview, keyboard, PyInstaller. External: the Claude Code CLI (`claude`), signed in to a subscription.

**Spec:** `docs/superpowers/specs/2026-11-25-oncall-copilot-design.md`

## Global Constraints

- Platform: Windows 10/11; Python ≥ 3.11. Every subprocess and file I/O uses `encoding="utf-8"` explicitly.
- **Claude only through `brain/claude_cli.py`.** No `anthropic` SDK, and no API keys anywhere.
  - The child environment must drop `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN`.
  - Never pass `--bare`.
- **Isolation flags on every Claude call:** `--tools "" --strict-mcp-config --mcp-config {"mcpServers":{}} --setting-sources "" --disable-slash-commands --no-session-persistence --system-prompt-file <file>`, run from a neutral temp cwd.
- **Models:** the only allowed aliases are `haiku` and `sonnet`, or full IDs containing `haiku` or `sonnet`. Any model name containing `opus` (or anything else) raises `ValueError`.
- **Per-stage defaults:** live = `haiku`/`low`; deep = `sonnet`/`low`; report = `sonnet`/`medium`; ping = `haiku`/`low`.
- **Gate values:**
  - backchannel = under 4 words with no `?`, or in the backchannel list
  - quiet before turn 1.0 s; minimum gap between automatic turns 6 s
  - session rotation after 25 turns; deep cooldown 60 s
- **Timing values:**
  - VAD: silence 600 ms, maximum utterance 15 s
  - idle auth check 600 s; offline recheck 30 s; end-call suggestion after 45 s of silence on both channels
- **Output limits:**
  - Live JSON: `say` ≤ 200 chars, `next.text` ≤ 90, `cue` ≤ 60, `alt` ≤ 2 items × 90, `facts` ≤ 5 items × 60.
  - Knowledge-base snippets: ≤ 3 per turn, ≤ 600 chars each, never resent within one session.
- Live system prompt must be byte-identical across calls: no timestamps, ticket text or per-call data.
- **UI simplicity rule:**
  - The live view shows only the status dot, timer, End call, SAY THIS, NEXT, an optional cue, More ▾ and Help me.
  - Everything else lives in the drawer.
  - No redraw while the engineer is speaking, and no redraw on `chg:0`.
- Audio never leaves the machine. Audio retention is off by default.
- Capture and transcription must keep running when Claude is unavailable.

## Review Focus

1. **Claude CLI missing from PATH:** startup shows red "Claude CLI not found" with the install fix. The app still opens and allows transcript-only calls. Pinned in Task 4.
2. **Non-ASCII text** (client names, `é`, smart quotes, `€`) going through the CLI's stdin and stdout on Windows: it round-trips intact with no `UnicodeDecodeError` (the cp1252 default). Pinned in Task 2.
3. **Model replies that aren't clean JSON** (preamble, code fences, truncated JSON, empty): treated as "no change". Raw text never reaches the panel, and the call keeps going. Pinned in Task 11.
4. **Audio device disappears mid-call** (headset unplugged): the capture source reopens the current default device and the pipeline keeps running. The cue line shows "Audio device changed" and nothing crashes. Pinned in Task 8.
5. **End call pressed while a live turn or deep analysis is in flight:** late results are dropped, the post-call view never shows stale guidance, and the report uses the final state. Pinned in Task 17.

---

## File Map

```
pyproject.toml, .gitignore, README.md
config/settings.yaml, config/engineer.yaml, config/vocabulary.txt
prompts/live_guidance.md, prompts/deep_troubleshoot.md, prompts/post_call_report.md
playbooks/_base.md, status_check.md, troubleshooting.md, escalation.md, difficult_client.md
knowledge/.gitkeep
samples/status_check.json, troubleshooting.json, escalation.json
scripts/export_whisper.py, scripts/smoke_audio.py
oncall_copilot.spec                         (PyInstaller)
src/oncall_copilot/
  __main__.py          CLI entry: run | replay | usage | health
  config.py            Settings models + load_settings
  app.py               lifecycle: startup, start/end call, timers
  audio/capture.py     AudioFrame, AudioSource, WasapiCapture, WavFileSource, to_16k_mono
  audio/vad.py         VoiceDetector, SileroDetector, Segmenter, Utterance
  audio/echo.py        is_echo
  audio/pipeline.py    TranscriptPipeline
  stt/base.py          Transcriber protocol, make_transcriber
  stt/openvino_whisper.py, stt/faster_whisper.py
  session/models.py    Segment, Fact, CaseState, CallSession
  session/store.py     CallStore
  brain/claude_cli.py  ClaudeCli, CallResult, Usage, ErrorKind, classify_error, LiveSession
  brain/usage.py       UsageLog, summarize, format_report
  brain/health.py      Level, HealthStatus, check_startup, check_auth_only, HealthMonitor
  brain/gates.py       is_backchannel, TurnGate
  brain/prompts.py     build_live_system, build_turn_message, build_seed_message, build_deep_prompt
  brain/schemas.py     LiveReply, NextAction, DeepReply, Report, parse_live_reply, parse_model
  brain/live.py        LiveGuide, GuidanceUpdate, GuidanceStatus
  brain/deep.py        DeepAnalyzer
  brain/report.py      compact_transcript, ReportGenerator, render_markdown
  kb/base.py           Snippet, KnowledgeSource, SentTracker
  kb/local_bm25.py     LocalBM25Source
  ui/model.py          PanelModel (pure view model)
  ui/bridge.py         pywebview window + js_api + hotkey
  ui/web/index.html, app.js, styles.css
  replay/cli.py        replay command
tests/fakes/fake_claude.py   scriptable stand-in for the claude CLI
tests/...                    one test module per source module
```

---

## Milestone 1: Claude access and health

### Task 1: Repository, packaging and settings

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `README.md`, `config/settings.yaml`, `config/engineer.yaml`, `config/vocabulary.txt`, `knowledge/.gitkeep`, `src/oncall_copilot/__init__.py`, `src/oncall_copilot/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `load_settings(root: Path) -> Settings`, where `Settings` has `.audio`, `.vad`, `.stt`, `.claude`, `.gates`, `.timers`, `.ui`, `.paths` sub-models (pydantic v2, `extra="forbid"`).
  - `Settings.claude.stages: dict[str, StageCfg]` with keys `live`, `deep`, `report`, `ping`.
  - `StageCfg(model: str, effort: str, timeout_s: float)`.
  - `Settings.claude.cli: list[str]`, default `["claude"]`.
  - `Settings.paths.data_dir`, default `%APPDATA%/OnCallCopilot`.

- [ ] **Step 1:** Run `git init` in the project root. `.gitignore` covers `.venv/`, `__pycache__/`, `*.jsonl`, `models/`, `dist/`, `build/`.
- [ ] **Step 2: Write the failing test**

```python
def test_defaults_match_spec(tmp_path):
    s = load_settings(PROJECT_ROOT)
    assert s.vad.silence_ms == 600 and s.vad.max_utterance_ms == 15000
    assert s.gates.min_words == 4 and s.gates.min_gap_s == 6 and s.gates.quiet_s == 1.0
    assert s.gates.rotation_turns == 25 and s.gates.deep_cooldown_s == 60
    assert (s.claude.stages["live"].model, s.claude.stages["live"].effort) == ("haiku", "low")
    assert (s.claude.stages["deep"].model, s.claude.stages["deep"].effort) == ("sonnet", "low")
    assert (s.claude.stages["report"].model, s.claude.stages["report"].effort) == ("sonnet", "medium")
    assert s.timers.idle_auth_check_s == 600 and s.timers.offline_recheck_s == 30
    assert s.timers.end_call_suggest_s == 45
    assert s.audio.keep_audio is False
    assert s.stt.model == "whisper-small.en" and s.stt.device == "GPU"

def test_opus_rejected(tmp_path):
    # copy settings.yaml with live.model = "opus"
    with pytest.raises(ValidationError): load_settings(tmp_path)

def test_unknown_key_rejected(tmp_path): ...
```

- [ ] **Step 3:** Run `pytest tests/test_config.py -v`. Expected: FAIL (module missing).
- [ ] **Step 4:** Write `pyproject.toml`: src layout, Python ≥ 3.11, dependencies from Tech Stack, `[project.scripts] oncall-copilot = "oncall_copilot.__main__:main"`, and pytest markers `live` (real CLI) and `slow`.
- [ ] **Step 5:** Write `config/settings.yaml` with the Global Constraints values. Write `config.py`, where a validator on `StageCfg.model` accepts only names containing `haiku` or `sonnet`.
- [ ] **Step 6:** `engineer.yaml` gets the keys `name, company, tone, verbosity, experience, phrases_prefer[], phrases_avoid[], sign_off`. `vocabulary.txt` gets 3 placeholder terms.
- [ ] **Step 7:** Run `pip install -e .[dev]` then `pytest tests/test_config.py -v`. Expected: PASS.
- [ ] **Step 8:** Commit the spec, the plan and the scaffold: `git commit -m "chore: scaffold project and settings"`.

### Task 2: Claude CLI one-shot calls and usage log

**Files:**
- Create: `src/oncall_copilot/brain/__init__.py`, `brain/claude_cli.py`, `brain/usage.py`, `tests/fakes/fake_claude.py`
- Test: `tests/brain/test_claude_cli.py`, `tests/brain/test_usage.py`

**Interfaces:**
- Consumes: `StageCfg` (Task 1).
- Produces:
  - `ErrorKind = Literal["auth","limit","network","timeout","parse","other"]`
  - `classify_error(text: str) -> ErrorKind`
  - `Usage(input_tokens, output_tokens, thinking_tokens, cache_read, cache_creation, wall_ms)` (dataclass, all ints)
  - `CallResult(ok: bool, text: str | None, error_kind: ErrorKind | None, error_text: str | None, usage: Usage)`
  - `ClaudeCli(cli: Sequence[str], log: UsageLog, cwd: Path | None = None)` with:
    - `.child_env() -> dict[str,str]`
    - `.base_args(model: str, effort: str | None, system_file: Path) -> list[str]`
    - `.one_shot(prompt: str, *, system: str, stage: StageCfg, purpose: str, retries: int = 1) -> CallResult`
    - `.version() -> str | None`
    - `.auth_status() -> dict | None`
  - `UsageLog(path: Path)` with `.record(purpose: str, model: str, r: CallResult, attempt: int)`.
  - `summarize(path) -> dict[str, PurposeStats]` and `format_report(stats) -> str`.

**Fake CLI contract** (`tests/fakes/fake_claude.py`, run as `[sys.executable, fake_claude.py]`):
- Appends its argv as one JSON line to `$FAKE_CLAUDE_ARGV_LOG`.
- `--version` prints `2.1.295 (Claude Code)`.
- `auth status --json` prints JSON according to `$FAKE_CLAUDE_AUTH`:
  - `ok` gives `loggedIn:true, authMethod:"claude.ai", subscriptionType:"pro"`
  - `logged_out` gives `loggedIn:false`
  - `api_key` gives `authMethod:"api_key"`
- With `-p --output-format json`: reads stdin and prints the envelope `{"result": ..., "is_error": ..., "usage": {...}, "modelUsage": {...}, "duration_ms": ...}`. The result depends on `$FAKE_CLAUDE_MODE`:
  - `echo`: result = stdin
  - `json:<payload>`: result = payload
  - `limit`: `is_error:true`, result "Claude usage limit reached. Resets 5pm"
  - `auth`: `is_error:true`, result "Not logged in · Please run /login"
  - `sleep:<s>`: sleeps that many seconds
  - `garbage`: non-JSON stdout
- With `--input-format stream-json` (used in Task 3): reads one JSON line per user message and emits one `{"type":"result", ...}` line per message, using the same modes. `die_after:<n>` exits after n results.

- [ ] **Step 1: Write the failing tests**

```python
def test_child_env_drops_api_keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x"); monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "y")
    env = make_cli().child_env()
    assert "ANTHROPIC_API_KEY" not in env and "ANTHROPIC_AUTH_TOKEN" not in env

def test_isolation_flags_present_and_no_bare(argv_log):
    make_cli().one_shot("hi", system="S", stage=StageCfg("haiku","low",30), purpose="ping")
    argv = last_argv(argv_log)
    for flag in ["--tools", "--strict-mcp-config", "--setting-sources", "--disable-slash-commands",
                 "--no-session-persistence", "--system-prompt-file", "--effort"]:
        assert flag in argv
    assert "--bare" not in argv and argv[argv.index("--model")+1] == "haiku"

def test_runs_in_neutral_cwd(argv_log): ...  # fake records os.getcwd(); must not be the project root

def test_echo_roundtrip_unicode(mode_echo):
    r = make_cli().one_shot("Zoë paid €40 — “urgent”", system="S", stage=LIVE, purpose="t")
    assert r.ok and r.text == "Zoë paid €40 — “urgent”"          # Review Focus 2

def test_limit_error_classified(mode_limit):
    r = make_cli().one_shot("x", system="S", stage=LIVE, purpose="t", retries=0)
    assert not r.ok and r.error_kind == "limit"

def test_timeout_kills_and_retries_once(mode_sleep_5):
    r = make_cli().one_shot("x", system="S", stage=StageCfg("haiku","low",1), purpose="t", retries=1)
    assert r.error_kind == "timeout" and count_rows(log, purpose="t") == 2

def test_garbage_stdout_is_parse_error(mode_garbage): ...  # error_kind == "parse"

def test_usage_rows_tagged_by_purpose(mode_echo, tmp_path):
    ...; stats = summarize(log_path)
    assert stats["ping"].calls == 1 and "ping" in format_report(stats)

@pytest.mark.live
def test_real_cli_ping():  # run manually once: pytest -m live
    r = ClaudeCli(["claude"], UsageLog(tmp)).one_shot("Reply with exactly: OK", system="Reply tersely.",
                                                     stage=StageCfg("haiku","low",60), purpose="ping")
    assert r.ok and "OK" in r.text
```

- [ ] **Step 2:** Run `pytest tests/brain -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `claude_cli.py`. Port the recipe from `~/.claude/skills/claude-on-subscription/scripts/claude_call.py`:
  - prompt on stdin, system prompt in a temp file
  - on Windows, the process tree is killed with `taskkill /F /T /PID`
  - `subprocess.run(..., encoding="utf-8", errors="replace")`
  - `thinking_tokens` is summed from `modelUsage[*].thinkingTokens`

  `classify_error` patterns (case-insensitive), first match wins:
  - limit: `usage limit|limit reached|rate limit|5-hour|weekly limit`
  - auth: `not logged in|/login|authentication|401|oauth|invalid api key`
  - network: `enotfound|econnrefused|etimedout|getaddrinfo|network`
  - anything else: `other`
- [ ] **Step 4:** Implement `usage.py`. Each row: `ts, purpose, model, attempt, ok, error_kind, input, output, thinking, cache_read, cache_creation, wall_ms`. Stats per purpose: calls, failures, token sums, cache hit % (`cache_read / (input + cache_read + cache_creation)`), and p50/p90 output tokens and wall time.
- [ ] **Step 5:** Run `pytest tests/brain -v -m "not live"`. Expected: PASS. Then run `pytest -m live -k ping -v` once. Expected: PASS against the real CLI.
- [ ] **Step 6:** Commit: `feat: subscription Claude CLI wrapper and usage log`.

### Task 3: Persistent live session

**Files:**
- Modify: `brain/claude_cli.py`
- Test: `tests/brain/test_live_session.py`

**Interfaces:**
- Consumes: `ClaudeCli`, `CallResult`, `StageCfg`.
- Produces: `LiveSession(cli: ClaudeCli, *, system: str, stage: StageCfg, purpose: str = "live")` with:
  - `.start() -> None`
  - `.send(text: str) -> CallResult` (blocks until the next `result` event or `stage.timeout_s`)
  - `.close() -> None`
  - `.alive: bool`
  - `.turns: int`

- [ ] **Step 1: Write the failing tests**

```python
def test_two_turns_one_process(mode_json_chg0):
    s = LiveSession(cli, system="S", stage=LIVE); s.start()
    assert s.send("C: hello").ok and s.send("C: more").ok
    assert s.turns == 2 and argv_count(argv_log, "-p") == 1      # one process for both turns

def test_stream_flags(argv_log):  # --input-format stream-json --output-format stream-json --verbose + isolation flags

def test_dead_process_reports_error(mode_die_after_1):
    s.start(); s.send("a"); r = s.send("b")
    assert not r.ok and not s.alive

def test_close_kills_tree(): ...  # after close(), process poll() is not None

def test_each_turn_logged(): ...  # UsageLog has 2 rows purpose="live"

@pytest.mark.live
def test_real_session_latency():
    # haiku/low, 3 turns, assert each ok and wall_ms < 3000
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement `LiveSession` with `Popen(stdin=PIPE, stdout=PIPE, encoding="utf-8")` and a reader thread that pushes `result` events onto a `queue.Queue`. Each message written is `{"type":"user","message":{"role":"user","content":text}}` followed by a newline. Each turn's usage comes from that turn's result event.
- [ ] **Step 4:** Run the tests. Expected: PASS. Run `pytest -m live -k latency` once and record the measured wall times in the commit message.
- [ ] **Step 5:** Commit: `feat: persistent stream-json live session`.

### Task 4: Health checks

**Files:**
- Create: `brain/health.py`
- Test: `tests/brain/test_health.py`

**Interfaces:**
- Consumes: `ClaudeCli`, `classify_error`, `Settings`.
- Produces:
  - `Level(Enum): GREEN, AMBER, RED`
  - `HealthStatus(level: Level, message: str, fix: str | None)`
  - `check_startup(cli: ClaudeCli, s: Settings) -> HealthStatus` (version, then auth, then ping)
  - `check_auth_only(cli) -> HealthStatus`
  - `status_from_result(r: CallResult, slow_ms: int = 4000) -> HealthStatus`
  - `HealthMonitor(cli, s, on_change: Callable[[HealthStatus], None])` with `.start_idle()`, `.stop()`, `.report(result: CallResult)`

**Exact copy** (message / fix):

| Condition | Level | Message | Fix |
|---|---|---|---|
| CLI missing | RED | "Claude CLI not found" | "Install Claude Code, then run `claude auth login`" |
| logged out | RED | "Not signed in to Claude" | "Run `claude auth login`" |
| `authMethod` ≠ `claude.ai` | RED | "Claude is not using a subscription login" | "Run `claude auth login` with your Claude account" |
| limit | RED | "Subscription limit reached" | "Wait for your limit to reset" |
| network | RED | "No network" | "Check your connection" |
| slow or retried | AMBER | "Claude is slow" | None |
| ok | GREEN | "Connected" | None |

- [ ] **Step 1: Write the failing tests**, one per table row:
  - `test_cli_missing` uses `cli=["does-not-exist-xyz"]` (Review Focus 1)
  - `test_logged_out`, `test_api_key_auth`, `test_limit_on_ping`, `test_slow_is_amber`, `test_ok_is_green`
  - `test_idle_check_uses_no_tokens`: run `HealthMonitor` idle with interval 0.1 s for 0.35 s; the argv log has only `auth status` calls and no `-p`
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. `check_startup` stops at the first failing check. The ping is `one_shot("Reply with exactly: OK", system="Reply tersely.", stage=s.claude.stages["ping"], purpose="ping", retries=0)`. `HealthMonitor` uses a daemon thread with `threading.Event` waits, and calls `on_change` only when the level or message changes.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: startup and idle Claude health checks`.

## Milestone 2: Live transcript

### Task 5: Session models and call store

**Files:**
- Create: `session/__init__.py`, `session/models.py`, `session/store.py`
- Test: `tests/session/test_store.py`

**Interfaces:**
- Produces:
  - `Speaker = Literal["client","engineer"]`
  - `Segment(speaker: Speaker, start: float, end: float, text: str)` (frozen dataclass)
  - `Fact(text: str)`
  - `CaseState(call_type: str | None, facts: list[str], hypotheses: list[dict], steps_done: list[str], open_questions: list[str], asked: list[str])` (pydantic)
  - `CallSession(call_id: str, started_at: datetime, ticket_context: str, segments: list[Segment], state: CaseState, ended_at: datetime | None)`
  - `CallStore(data_dir: Path)` with:
    - `.new_call(ticket_context: str = "") -> CallSession`
    - `.append_segment(cs, seg)`
    - `.save_state(cs)`
    - `.save_report(cs, md: str, data: dict)`
    - `.mark_report_pending(call_id)`
    - `.pending_reports() -> list[str]`
    - `.load(call_id) -> CallSession`

- [ ] **Step 1: Write the failing tests:**
  - `test_append_is_jsonl_and_ordered`: 3 segments; the file has 3 lines in the same order, and `load()` returns an equal session.
  - `test_unicode_segment_roundtrip`
  - `test_pending_report_listed_then_cleared_by_save_report`
  - `test_index_row_created`: SQLite `calls` table has the row `(call_id, started_at, ended_at, status)`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. The call directory is `data_dir/calls/<YYYYmmdd-HHMMSS-xxxx>/`. `append_segment` opens in append mode, so the transcript is never fully rewritten. The SQLite DB is `data_dir/calls.db`.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: call session models and store`.

### Task 6: Audio capture sources

**Files:**
- Create: `audio/__init__.py`, `audio/capture.py`, `scripts/smoke_audio.py`
- Test: `tests/audio/test_capture.py`

**Interfaces:**
- Produces:
  - `AudioFrame(speaker: Speaker, pcm: np.ndarray  # float32 mono 16 kHz, t: float)`
  - `class AudioSource(Protocol)`: `def frames(self) -> Iterator[AudioFrame]`, `def close(self) -> None`
  - `to_16k_mono(data: np.ndarray, rate: int, channels: int) -> np.ndarray` (uses `soxr`)
  - `WavFileSource(path: Path, speaker: Speaker, realtime: bool = False, frame_ms: int = 30)`
  - `WasapiCapture(speaker: Speaker, kind: Literal["loopback","mic"], device_name: str | None, frame_ms: int = 30, on_device_change: Callable[[], None] | None = None)`

- [ ] **Step 1: Write the failing tests:**
  - `test_to_16k_mono_downmix_and_resample`: 1 s of 48 kHz stereo becomes 16000 samples in [-1, 1].
  - `test_wav_source_frames`: a 1 s 16 kHz WAV gives about 33 frames of 480 samples, speaker preserved, t increasing.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. For `WasapiCapture`, PyAudioWPatch's `get_default_wasapi_loopback()` handles loopback and the default WASAPI input handles the mic. A configured `device_name` overrides either default by substring match.

  When a read fails (`OSError`), it calls `on_device_change`, waits 1 s, re-resolves the default device and reopens it. It never raises out of `frames()` unless `close()` was called.
- [ ] **Step 4:** Run. Expected: PASS. Then **manual check**: `python scripts/smoke_audio.py` plays a YouTube clip and speaks into the mic. It should print per-channel RMS levels with speaker labels for 10 s.
- [ ] **Step 5:** Commit: `feat: WASAPI loopback/mic capture and WAV source`.

### Task 7: VAD segmenter and echo filter

**Files:**
- Create: `audio/vad.py`, `audio/echo.py`
- Test: `tests/audio/test_vad.py`, `tests/audio/test_echo.py`

**Interfaces:**
- Consumes: `AudioFrame`.
- Produces:
  - `class VoiceDetector(Protocol)`: `def is_speech(self, pcm: np.ndarray) -> bool`
  - `SileroDetector(threshold: float = 0.5)`
  - `Utterance(speaker, start: float, end: float, audio: np.ndarray)`
  - `Segmenter(detector: VoiceDetector, silence_ms=600, max_ms=15000)` with `.push(frame) -> list[Utterance]`, `.in_speech: bool`, `.flush() -> list[Utterance]`
  - `is_echo(mic: Segment, client_recent: Sequence[Segment], overlap_s: float = 0.5, threshold: float = 0.8) -> bool`

- [ ] **Step 1: Write the failing tests** with a scripted `FakeDetector`:
  - `test_utterance_ends_after_600ms_silence`: 1 s speech + 0.6 s silence gives 1 utterance, end ≈ 1.0.
  - `test_short_pause_does_not_split`: a 300 ms gap gives 1 utterance.
  - `test_split_at_15s`: 16 s of continuous speech gives 2 utterances.
  - `test_in_speech_flag`
  - `test_echo_detected`: mic text "it's been failing since monday" overlapping client text "it has been failing since Monday" returns True.
  - `test_not_echo_when_no_overlap_in_time`
  - `test_not_echo_when_text_differs`
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Echo similarity is `difflib.SequenceMatcher` ratio on lower-cased, punctuation-stripped text. Time overlap means `mic.start < client.end + overlap_s and mic.end > client.start - overlap_s`.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: VAD segmenter and echo filter`.

### Task 8: Transcribers and transcript pipeline

**Files:**
- Create: `stt/__init__.py`, `stt/base.py`, `stt/openvino_whisper.py`, `stt/faster_whisper.py`, `scripts/export_whisper.py`, `audio/pipeline.py`
- Test: `tests/stt/test_factory.py`, `tests/audio/test_pipeline.py`

**Interfaces:**
- Consumes: `AudioSource`, `Segmenter`, `is_echo`, `Segment`, `Settings.stt`.
- Produces:
  - `class Transcriber(Protocol)`: `def transcribe(self, audio: np.ndarray, prompt_hint: str = "") -> str`
  - `make_transcriber(s: Settings) -> Transcriber`, which tries OpenVINO on `s.stt.device`, then OpenVINO on CPU, then faster-whisper int8 CPU, and logs which one loaded
  - `TranscriptPipeline(sources: list[AudioSource], detector_factory: Callable[[], VoiceDetector], transcriber: Transcriber, vocab_hint: str, on_segment: Callable[[Segment], None], on_speaking: Callable[[Speaker, bool], None], on_notice: Callable[[str], None])` with `.start()`, `.stop()`

- [ ] **Step 1: Write the failing tests:**
  - `test_factory_falls_back_to_cpu_then_faster_whisper`: monkeypatch the OpenVINO constructor to raise for "GPU", then for "CPU". The factory returns `FasterWhisperTranscriber` (constructor also monkeypatched).
  - `test_pipeline_labels_and_orders`: `WavFileSource`s for both speakers, `FakeDetector`, and a `FakeTranscriber` that returns fixed text per call. `on_segment` receives `Segment`s with the right speakers, sorted by start time.
  - `test_pipeline_drops_echo`
  - `test_on_speaking_events`: engineer True then False.
  - `test_source_error_emits_notice_and_continues` (Review Focus 4): a source raises `OSError` once and then yields frames. `on_notice("Audio device changed")` is called once, segments still arrive, and nothing raises.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement the OpenVINO transcriber with `openvino_genai.WhisperPipeline(model_dir, device)`. Verify the current API in the openvino-genai docs; pass `initial_prompt` if supported, otherwise skip the hint. Model directory: `data_dir/models/<s.stt.model>-ov`.

  `scripts/export_whisper.py` runs `optimum-cli export openvino --model openai/<name> <dir>`. The pipeline uses one capture thread per source and one transcription worker thread fed by a `queue.Queue`. Utterances are transcribed in end-time order.
- [ ] **Step 4:** Run. Expected: PASS. Then **manual check**: export the model and run a 10 s WAV through `make_transcriber` with a real model. The log shows "OpenVINO GPU" or the fallback that loaded, and the text is sensible.
- [ ] **Step 5:** Commit: `feat: OpenVINO/faster-whisper transcription pipeline`.

### Task 9: Panel view model and UI shell with live transcript

**Files:**
- Create: `ui/__init__.py`, `ui/model.py`, `ui/bridge.py`, `ui/web/index.html`, `ui/web/app.js`, `ui/web/styles.css`, `src/oncall_copilot/__main__.py`, `src/oncall_copilot/app.py` (minimal: startup health, start/stop transcript)
- Test: `tests/ui/test_model.py`

**Interfaces:**
- Consumes: `HealthStatus`, `Segment`, `CallStore`, `TranscriptPipeline`, `check_startup`.
- Produces:
  - `PanelModel` with:
    - `.mode: Literal["idle","live","post_call"]`
    - `.set_health(h: HealthStatus)`
    - `.start_call()`
    - `.add_segment(seg)`
    - `.set_engineer_speaking(b: bool)`
    - `.set_cue(text: str | None)`
    - `.toggle_drawer()`
    - `.to_view() -> dict`
  - The view keys are exactly: `mode, status{level,text}, timer_s, say, next{kind,text,kb}, cue, drawer_open, drawer{alt[],troubleshooting{likely,done[]},facts[],transcript[]}, transcript_only, post{summary,next_steps[],email,ticket_note}`.
  - `Bridge(model: PanelModel, api: object)` opens the window and pushes `window.render(view)` through `evaluate_js` on every change.
  - `App(settings)` with `.startup()`, `.start_call(ticket_context: str)`, `.end_call()`.

- [ ] **Step 1: Write the failing tests:**
  - `test_idle_view`: `mode == "idle"`, no say, drawer closed.
  - `test_status_text_only_when_not_green`: GREEN gives `status.text == ""`; RED gives the message.
  - `test_red_health_start_is_transcript_only`
  - `test_segments_go_to_drawer_transcript_only`: the live view's top-level keys contain no transcript.
  - `test_timer_counts_from_start`
  - `test_keep_audio_writes_wavs` (in `tests/test_app_lifecycle.py`): with `audio.keep_audio: true`, `App.start_call`/`end_call` on `WavFileSource`s leaves `client.wav` and `engineer.wav` in the call folder. With the default `false`, no WAV is written.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement `PanelModel`, then the HTML/JS/CSS matching the spec §5.7 sketches:
  - 380 px window, always on top, docked right
  - idle view: Start call plus a collapsible "+ Add ticket details"
  - live view: status dot, timer, End call, SAY THIS, NEXT, cue line, More ▾, Help me
  - transcript inside the drawer

  `__main__.py` gives `run` (default) and `health` (prints `check_startup` and exits 0 when green, 1 otherwise). `App.startup` runs the health check on a thread, and Start call is disabled until it returns.
- [ ] **Step 4:** Run. Expected: PASS. Then **manual check**: `oncall-copilot` opens the panel, shows a green dot, and Start call shows the live transcript in the drawer while you speak and play audio.
- [ ] **Step 5:** Commit: `feat: side panel shell with live transcript`.

## Milestone 3: Live guidance

### Task 10: Gates

**Files:**
- Create: `brain/gates.py`
- Test: `tests/brain/test_gates.py`

**Interfaces:**
- Produces:
  - `is_backchannel(text: str, min_words: int = 4, phrases: Sequence[str] = DEFAULT_BACKCHANNEL) -> bool`
  - `TurnGate(min_gap_s=6.0, quiet_s=1.0)` with:
    - `.note_client_segment(seg)`
    - `.ready(now: float, engineer_speaking: bool, client_speaking: bool) -> bool`
    - `.mark_fired(now)`
    - `.force()`: the next `ready` returns True regardless of gap or quiet

  `DEFAULT_BACKCHANNEL = ("ok","okay","yeah","yes","sure","mm-hmm","mhm","uh-huh","right","thanks","thank you","one sec","hold on","got it")`.

- [ ] **Step 1: Write the failing tests:**
  - `test_backchannel_phrases`: "Okay." and "mm-hmm" give True.
  - `test_short_question_is_not_backchannel`: "Is it down?" gives False.
  - `test_substantive_not_backchannel`
  - `test_not_ready_before_quiet`
  - `test_not_ready_within_min_gap`
  - `test_ready_after_quiet_and_gap`
  - `test_backchannel_only_does_not_arm`: only backchannel segments since the last fire mean `ready` stays False.
  - `test_force_bypasses`
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. The gate is armed only by a non-backchannel client segment.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: turn gates and backchannel filter`.

### Task 11: Prompts, playbooks, schemas and case state

**Files:**
- Create: `prompts/live_guidance.md`, `prompts/deep_troubleshoot.md`, `prompts/post_call_report.md`, `playbooks/*.md` (5 files), `brain/prompts.py`, `brain/schemas.py`
- Modify: `session/models.py` (CaseState merge methods)
- Test: `tests/brain/test_prompts.py`, `tests/brain/test_schemas.py`, `tests/session/test_state.py`

**Interfaces:**
- Consumes: `Settings`, `Segment`, `CaseState`, `Snippet` (Task 12 defines `Snippet(id, doc, section, text, score)`; define it here in `kb/base.py` if Task 12 hasn't run yet).
- Produces:
  - `build_live_system(root: Path) -> str`: the live prompt with `{engineer_profile}`, `{playbooks}` and `{schema}` filled in.
  - `build_turn_message(new: Sequence[Segment], snippets: Sequence[Snippet], ticket_context: str = "", forced: bool = False) -> str`: lines `C: …` / `E: …`, then `[KB <id>] text`, then `[HELP]` when forced.
  - `build_seed_message(state: CaseState, last: Sequence[Segment]) -> str` (≤ 1500 chars)
  - `build_deep_prompt(state, last20: Sequence[Segment], snippets) -> str`
  - `NextAction(kind: Literal["ask","do"], text: str, src: str)`
  - `LiveReply(chg: int, say: str | None, next: NextAction | None, cue: str | None, alt: list[str], type: str | None, facts: list[str], needs_deeper: bool)`
  - `DeepReply(hypotheses: list[{text, likelihood, evidence, src}], next_steps: list[str], ruled_out: list[str])`
  - `Report` (fields per spec §5.5.6: `summary, call_type, issue_in_client_words, timeline[], root_cause{status,text,evidence}, status, next_steps[{text,owner,due}], open_questions[], client_email, ticket_note, coaching{went_well[],try_next[]}`)
  - `parse_live_reply(text: str | None) -> LiveReply | None`
  - `parse_model(text, cls) -> BaseModel | None`
  - `CaseState.merge_live(r: LiveReply)`, `.merge_deep(r: DeepReply)`, `.mark_asked(q: str)`

- [ ] **Step 1: Write the failing tests:**

```python
def test_live_system_is_byte_identical_and_static():
    a, b = build_live_system(ROOT), build_live_system(ROOT)
    assert a == b and not re.search(r"\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}", a)
    assert "chg" in a and "needs_deeper" in a and ENGINEER_NAME in a

def test_turn_message_only_new_lines():
    m = build_turn_message([seg("client","It fails"), seg("engineer","Ok")], [], forced=True)
    assert m.splitlines()[:2] == ["C: It fails", "E: Ok"] and m.endswith("[HELP]")

def test_seed_message_bounded(): assert len(build_seed_message(big_state, many_segments)) <= 1500

@pytest.mark.parametrize("raw", ['{"chg":0}', '```json\n{"chg":0}\n```', 'Sure! {"chg":0}'])
def test_parse_tolerant(raw): assert parse_live_reply(raw).chg == 0

@pytest.mark.parametrize("raw", [None, "", "not json", '{"chg":1, "say": "trunc'])
def test_parse_bad_returns_none(raw): assert parse_live_reply(raw) is None   # Review Focus 3

def test_limits_clamped():
    r = parse_live_reply(json.dumps({"chg":1,"say":"x"*500,"alt":["a"*200]*5,"facts":["f"]*9}))
    assert len(r.say) <= 200 and len(r.alt) == 2 and len(r.alt[0]) <= 90 and len(r.facts) == 5

def test_merge_live_dedupes_facts(): ...
def test_merge_deep_replaces_hypotheses(): ...
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Write the prompt files.
  - `live_guidance.md` must state:
    - the role (coach to a live support engineer)
    - "reply with JSON only"
    - the schema with the Global Constraints character limits
    - "`{"chg":0}` when nothing meaningful changed"
    - "one `next` action only"
    - "`cue` only when it matters"
    - "never invent facts about the client's environment"
    - "`src` = `kb:<id>` only when a `[KB]` snippet supports it"
    - "`needs_deeper: true` when diagnosis needs more than one obvious step"
    - "speak in the engineer's voice per profile"
  - Playbooks: 5–10 bullet lines each.
  - Implement `prompts.py` with deterministic ordering (playbooks sorted by filename, YAML dumped with `sort_keys=True`).
  - Implement `schemas.py`: extract the first balanced `{...}` and `json.loads` it. Validation failure returns None. Clamp lengths by truncating, using pydantic `field_validator`s.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: prompts, playbooks, reply schemas and case state`.

### Task 12: Local knowledge source

**Files:**
- Create: `kb/__init__.py`, `kb/base.py`, `kb/local_bm25.py`
- Test: `tests/kb/test_bm25.py`

**Interfaces:**
- Produces:
  - `Snippet(id: str, doc: str, section: str, text: str, score: float)`
  - `class KnowledgeSource(Protocol)`: `def search(self, query: str, k: int = 3) -> list[Snippet]`
  - `LocalBM25Source(folder: Path, min_score: float = 1.0, max_chars: int = 600)`
  - `SentTracker` with `.filter_new(snips) -> list[Snippet]`, `.reset()`

- [ ] **Step 1: Write the failing tests:**
  - `test_finds_relevant_section`: two `.md` docs, and the query "api token expired" returns the auth doc first, with id `auth-guide#<n>`.
  - `test_below_threshold_returns_empty`
  - `test_snippet_truncated_to_600`
  - `test_pdf_indexed`: generate a tiny PDF with pypdf, or skip if generating one is impractical.
  - `test_empty_folder_ok`: returns [] and doesn't raise.
  - `test_sent_tracker_dedupes`
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Sections split on Markdown headings, or blank-line paragraphs for text and PDF. The tokenizer lower-cases and splits on `\W+`. Uses `rank_bm25.BM25Okapi`.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: local BM25 knowledge source`.

### Task 13: Live guidance engine

**Files:**
- Create: `brain/live.py`
- Test: `tests/brain/test_live_guide.py`

**Interfaces:**
- Consumes: `LiveSession`, `TurnGate`, `is_backchannel`, `build_live_system`, `build_turn_message`, `build_seed_message`, `parse_live_reply`, `CaseState`, `KnowledgeSource`, `SentTracker`, `HealthMonitor.report`.
- Produces:
  - `GuidanceUpdate(say, next: NextAction | None, cue, alt, call_type, facts, kb: bool)`
  - `GuidanceStatus(paused: bool, message: str)`
  - `LiveGuide(session_factory: Callable[[], LiveSession], gate: TurnGate, kb: KnowledgeSource, state: CaseState, s: Settings, on_update: Callable[[GuidanceUpdate], None], on_status: Callable[[GuidanceStatus], None], on_needs_deeper: Callable[[], None], on_result: Callable[[CallResult], None])` with:
    - `.begin(ticket_context: str) -> bool`: starts the session and sends the pre-warm; True when ok
    - `.on_segment(seg)`
    - `.tick(now, engineer_speaking, client_speaking)`
    - `.help_now()`
    - `.recheck() -> bool`: while paused, runs `check_auth_only` and a respawn; True means resumed
    - `.end()`
    - `.generation: int` (incremented on `end()`; results from older generations are dropped)

  Use a `FakeLiveSession` in tests that returns scripted replies.

- [ ] **Step 1: Write the failing tests:**
  - `test_prewarm_sends_ticket_context_and_expects_chg0`
  - `test_backchannel_does_not_send`
  - `test_turn_sends_only_new_segments`: second turn content excludes first-turn lines.
  - `test_chg0_emits_no_update_but_merges_facts`
  - `test_update_has_kb_flag_when_src_kb`
  - `test_kb_snippet_not_resent`
  - `test_one_request_in_flight`: a slow fake plus two ticks gives one send.
  - `test_rotation_after_25_turns_seeds_state`: turn 26 goes to a new session whose first message starts with the seed.
  - `test_long_call_input_bounded`: 60 turns give 3 sessions, and every message is ≤ 4000 chars.
  - `test_failure_retry_then_respawn_then_pause`: on the fake failing 3×, `on_status(paused=True, "Guidance paused — transcript still recording")`.
  - `test_resume_after_recheck`: after a pause, `recheck()` succeeding emits `paused=False`.
  - `test_needs_deeper_calls_callback`
  - `test_bad_reply_is_no_change` (Review Focus 3): fake returns "garbage"; no update, no exception, call continues.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Sends run on a single worker thread.
  - The KB query is the last 3 client lines plus the top hypothesis text.
  - On failure: retry once on the same session if alive; else respawn with the seed message; then pause.
  - `recheck()` runs `check_auth_only` plus a respawn. The app calls it every `offline_recheck_s` while paused.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: live guidance engine with gating, rotation and recovery`.

### Task 14: Deep troubleshooting

**Files:**
- Create: `brain/deep.py`
- Test: `tests/brain/test_deep.py`

**Interfaces:**
- Consumes: `ClaudeCli.one_shot`, `build_deep_prompt`, `parse_model(DeepReply)`, `CaseState.merge_deep`.
- Produces: `DeepAnalyzer(cli: ClaudeCli, s: Settings, system: str, on_done: Callable[[DeepReply], None])` with:
  - `.request(state: CaseState, last20: Sequence[Segment], snippets, now: float) -> bool`: False when on cooldown or already running
  - `.cancel()`: results after cancel are dropped

- [ ] **Step 1: Write the failing tests:**
  - `test_runs_sonnet_low_in_background`: the argv has `--model sonnet --effort low`, and `on_done` is called with the parsed reply.
  - `test_cooldown_60s`: a second request at now+30 returns False; at now+61 it returns True.
  - `test_cancel_drops_result`
  - `test_parse_failure_no_callback`
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement on a daemon thread, with `purpose="deep"`.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: on-demand Sonnet deep troubleshooting`.

### Task 15: Guidance in the panel

**Files:**
- Modify: `ui/model.py`, `ui/web/*`, `ui/bridge.py`, `app.py`
- Test: `tests/ui/test_model.py` (extend)

**Interfaces:**
- Consumes: `GuidanceUpdate`, `GuidanceStatus`, `DeepReply`, `LiveGuide`, `DeepAnalyzer`.
- Produces:
  - `PanelModel.apply_guidance(u: GuidanceUpdate)`, `.apply_deep(r: DeepReply)`, `.apply_status(st: GuidanceStatus)`, `.mark_asked(text)`
  - Hotkey `Ctrl+Shift+Space` triggers `App.help_now()`. Drawer button "Think deeper" triggers `App.think_deeper()`.

- [ ] **Step 1: Write the failing tests:**
  - `test_guidance_frozen_while_engineer_speaking`: apply while speaking leaves the view unchanged; on `set_engineer_speaking(False)` the latest update shows.
  - `test_only_latest_pending_update_applied`
  - `test_main_view_minimal`: the live view has a non-empty `say`, `next`, and `cue` only when set. Alt, troubleshooting and facts are only under `drawer`.
  - `test_kb_badge`
  - `test_deep_fills_drawer_troubleshooting`
  - `test_paused_status_uses_cue_line`
  - `test_changed_flag_for_highlight`: the view carries a `changed: ["say"]` list for the fade highlight.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement the model. Then wire up `App`:
  - `start_call` runs `check_auth_only`, then `LiveGuide.begin`, then starts the pipeline.
  - A tick loop runs every 250 ms.
  - Segments go to `LiveGuide`, `PanelModel` and `CallStore`.
  - Mic `on_speaking` goes to `PanelModel.set_engineer_speaking` and `gate`.

  JS: fade-in of 150 ms, highlight of 1 s on changed fields, and clicking an alt question calls `mark_asked`.
- [ ] **Step 4:** Run. Expected: PASS. Then **manual check**: role-play a call with another person or a YouTube support video on speakers.
  - Guidance appears about 1–3 s after the client stops.
  - It doesn't change while you're talking.
  - The drawer holds the rest.
  - The hotkey works.
- [ ] **Step 5:** Commit: `feat: live guidance in the panel`.

## Milestone 4: End-of-call report

### Task 16: Report generation

**Files:**
- Create: `brain/report.py`
- Test: `tests/brain/test_report.py`

**Interfaces:**
- Consumes: `ClaudeCli.one_shot`, `parse_model(Report)`, `CallStore`, `CallSession`.
- Produces:
  - `compact_transcript(segs: Sequence[Segment]) -> str`
  - `ReportGenerator(cli, s: Settings, system: str)` with `.generate(cs: CallSession) -> Report | None`
  - `render_markdown(r: Report) -> str`
  - `retry_pending(store, gen) -> int`

- [ ] **Step 1: Write the failing tests:**
  - `test_compact_merges_same_speaker_and_strips_fillers`: "um, uh, like" are removed from `C: um it fails` + `C: since uh monday`, giving `C: it fails since monday`.
  - `test_report_uses_sonnet_medium_and_single_call`
  - `test_report_input_excludes_guidance_history`
  - `test_render_has_sections`: Summary, Next steps, Client email, Ticket note, Coaching.
  - `test_failure_marks_pending_and_retry_succeeds`
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement with `purpose="report"`. Filler list: `um, uh, er, ah, like, you know, i mean` (whole words only).
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: Sonnet end-of-call report`.

### Task 17: Post-call view and call lifecycle

**Files:**
- Modify: `app.py`, `ui/model.py`, `ui/web/*`
- Test: `tests/test_app_lifecycle.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `App.end_call()`
  - `App.copy(kind: Literal["email","ticket_note"])`
  - `App.open_call_folder()`
  - `App.generate_report()` (the retry button)
  - End-call suggestion cue: "Call quiet — end it?"

- [ ] **Step 1: Write the failing tests** with fakes for the pipeline, CLI and store:
  - `test_end_call_flow`: `end_call` stops the pipeline, calls `LiveGuide.end` and `DeepAnalyzer.cancel`, generates the report, and puts the model in `post_call` with the summary, next steps, email and ticket note.
  - `test_late_live_result_after_end_dropped` (Review Focus 5): a slow fake live turn finishes after `end_call`, and the post-call view is unchanged.
  - `test_late_deep_result_after_end_dropped`
  - `test_report_failure_shows_generate_button`: `post.report_pending == True`.
  - `test_silence_45s_suggests_end_without_ending`
  - `test_start_blocked_until_startup_health_done`
  - `test_red_health_runs_transcript_only`: no `LiveGuide.begin`, and the pipeline still runs.
  - `test_idle_monitor_started_after_startup`
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Copy uses the Tk clipboard or `pyperclip`. The post-call view shows a 3-line summary, the next steps with owners, Copy client email, Copy ticket note, and Open full report.
- [ ] **Step 4:** Run. Expected: PASS. Then **manual check**: a full role-play call through End call. The report appears in about 10–30 s, both copy buttons work, and the call folder contains `transcript.jsonl`, `state.json`, `report.md` and `report.json`.
- [ ] **Step 5:** Commit: `feat: post-call view and call lifecycle`.

## Milestone 5: Tuning loop

### Task 18: Replay harness, samples and usage report

**Files:**
- Create: `replay/__init__.py`, `replay/cli.py`, `samples/status_check.json`, `samples/troubleshooting.json`, `samples/escalation.json`
- Modify: `__main__.py` (add `replay`, `usage`)
- Test: `tests/replay/test_replay.py`

**Interfaces:**
- Consumes: `TranscriptPipeline`, `WavFileSource`, `LiveGuide`, `DeepAnalyzer`, `ReportGenerator`, `summarize`, `format_report`.
- Produces:
  - `run_replay(src: Path, s: Settings, speed: Literal["fast","realtime"], live_model: str | None, out_dir: Path) -> Path`, which writes `replay-<name>-<YYYYmmdd-HHMMSS>.md`
  - Script format: `[{"t": float_seconds, "speaker": "client"|"engineer", "text": str}]`
  - Commands:
    - `oncall-copilot replay <script.json | call-dir | client.wav engineer.wav> [--speed fast|realtime] [--live-model haiku|sonnet]`
    - `oncall-copilot usage [--log PATH]`

- [ ] **Step 1: Write the failing tests** with the fake CLI:
  - `test_script_replay_timeline`: a 5-line script with 2 backchannels gives a timeline with 3 or fewer guidance entries, each `[mm:ss] SAY: … / NEXT: …`.
  - `test_replay_includes_report_and_token_summary`: the output has "## Report" and "## Tokens", including `live` and `report` rows.
  - `test_live_model_override_used`: the argv has `--model sonnet` for live.
  - `test_opus_override_rejected`
  - `test_call_dir_replay_reads_transcript_jsonl`
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
  - "fast" mode advances a virtual clock: the gate and tick use the script's timestamps, with no sleeping.
  - WAV pairs go through the real pipeline.
  - Samples have 15–30 lines each, realistic and generic, with no real company names.
- [ ] **Step 4:** Run. Expected: PASS. Then **manual check**: run `oncall-copilot replay samples/troubleshooting.json` against the real CLI, and read the timeline and token summary. Record the tokens per call in `README.md` under "Baseline".
- [ ] **Step 5:** Commit: `feat: replay harness, sample calls and usage report`.

## Milestone 6: Packaging

### Task 19: Windows build and first run

**Files:**
- Create: `oncall_copilot.spec`
- Modify: `app.py` (first-run model export and CLI prerequisite screen), `README.md` (install, sign-in, tuning files)
- Test: `tests/test_first_run.py`

**Interfaces:**
- Produces:
  - `ensure_whisper_model(s: Settings, export: Callable[[str, Path], None]) -> Path`: exports only when the model directory is missing.
  - Idle-view first-run states: "Preparing speech model…" and the red CLI-missing fix from Task 4.

- [ ] **Step 1: Write the failing tests:**
  - `test_model_exported_once`: export is called once, and the second call finds the directory and skips.
  - `test_export_failure_falls_back_message`: the idle cue reads "Speech model unavailable — using CPU fallback" when export raises and faster-whisper is available.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. The PyInstaller one-folder spec bundles `ui/web`, `config`, `prompts`, `playbooks` and `samples`. Models aren't bundled; they're exported or downloaded on first run into `data_dir/models`.
- [ ] **Step 4:** Run `pytest -v`. Expected: all PASS. Then run `pyinstaller oncall_copilot.spec`. Expected: `dist/oncall-copilot/oncall-copilot.exe`. **Manual check** on this laptop:
  - The exe starts and prepares the model on first run.
  - The dot is green.
  - A replayed sample and a live role-play both work.
  - Renaming `claude` off PATH shows the red fix and still allows transcript-only calls.
- [ ] **Step 5:** Commit: `build: PyInstaller package and first-run setup`.
