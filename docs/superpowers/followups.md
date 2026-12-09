# Follow-ups from the skeleton build

Deferred minor findings from per-task and final reviews (the final review triaged these as safe to defer). Parked: possible silent client channel when the default playback device switches mid-call without a read error (needs real-hardware check).

- Task 3: minor (deferred): private cross-class access (_popen_kwargs, cli[0], test reads s._proc)
- Task 3: minor (deferred): close() doesn't close stdout/stderr pipes or join reader threads
- Task 3: minor (deferred): LiveSession not thread-safe for concurrent send/close (relevant to Task 13/17 End-call)
- Task 3: minor (deferred): live latency test asserts cold first turn < 3000 ms (flaky margin)
- Task 4: minor (deferred): health.py:57 lowercase "not found" match too broad (could mislabel "model not found" as CLI missing)
- Task 4: minor (deferred): status_from_result `retried` never passed by report(); AMBER-on-retry untested — wire in Task 13/17 if retry info available
- Task 4: minor (deferred): on_change called outside lock (possible out-of-order status)
- Task 4: minor (deferred): idle tick also runs --version (free, but more than "auth status only")
- Task 4: minor (deferred): Ruling J fallback untested
- Task 5: minor (deferred): load() raises on torn last JSONL line after crash
- Task 5: minor (deferred): state.json/meta.json not written atomically (temp + os.replace)
- Task 5: minor (deferred): _connect return annotation wrong
- Task 5: minor (deferred): DB/meta ended_at could diverge if they disagree (COALESCE vs meta value)
- Task 6: minor (deferred): _drop_stream close calls outside _PA_LOCK (concurrent unplug recovery)
- Task 6: minor (deferred): per-chunk soxr.resample edge artifacts; use soxr.ResampleStream
- Task 6: minor (deferred): device_name match doesn't filter to WASAPI host API
- Task 6: minor (deferred): abandoned frames() generator keeps device; smoke script exits without joining threads
- Task 6: minor (deferred): WAV resample/stereo/realtime and _pick_device untested
- Task 6: minor (deferred): AudioFrame.t comment stale; live sources share _T0 base but WavFileSource uses per-source relative time
- Task 7: minor (deferred): is_echo flags two empty texts as echo (ratio 1.0)
- Task 7: minor (deferred): Silero recurrent state never reset between utterances
- Task 7: minor (deferred): detector flag lags up to ~32 ms (doc note)
- Task 7: minor (deferred): missing tests (start after 15 s cut, speaker propagation, nonzero t base, idle flush, echo threshold/overlap boundaries)
- Task 7: minor (deferred): SILERO_VAD_LICENSE missing trailing newline
- Task 9: minor (deferred): "no redraw while engineer speaking" not yet enforced (Task 15 owns)
- Task 9: minor (deferred): app.js api() undefined before pywebviewready
- Task 9: minor (deferred): chdir before resolving relative data_dir
- Task 9: minor (deferred): LOADING_SPEECH cue set outside lock — stale cue possible if end_call races
- Task 10: minor (deferred): ASCII-only normalization in gates (accented words split; non-Latin → backchannel); fullwidth ?
- Task 10: minor (deferred): mark_fired clears arming — caller must mark at decision time (carry to Task 13)
- Task 10: minor (deferred): test gaps (engineer segs ignored, backchannel after substantive, phrases/min_words override)
- Task 11: minor (deferred): extractor gives up after an unbalanced '{' in preamble (safe: no-change)
- Task 11: minor (deferred): NextAction.src "kb:" not checked against ids actually sent
- Task 11: minor (deferred): merge_deep drops next_steps; ruled_out stored as facts
- Task 12: minor (deferred): unreadable KB files skipped silently (no log); stem-only ids collide across subfolders; default min_score filtering untested; min_score=1.0 may filter everything on tiny KBs (recheck with real KB)
- Task 13: minor (deferred): tick() check-and-set not atomic — single-caller contract (Task 15 tick loop must be the only caller)
- Task 13: minor (deferred): begin()/recheck() after end() can block forever (use a fresh LiveGuide per call)
- Task 13: minor (deferred): pending lines unbounded during long pause (clipped in body)
- Task 13: minor (deferred): usage-limit failures still retried/respawned
- Task 14: minor (deferred): _run has no except — unexpected exceptions unlogged in daemon thread
- Task 15: minor (deferred): `changed` list persists across non-guidance renders (JS guards)
- Task 15: minor (deferred): app imports private capture._T0
- Task 15: minor (deferred): lastSay/lastNext not reset between calls (no flash on identical first line)
- Task 15: minor (deferred): Think deeper gives no feedback on cooldown
- Task 15: minor (deferred): fixed sleep(0.4) in test_app_guidance; no chg:0 view test
- Task 15: minor (deferred): slow evaluate_js under _state_lock can stall merges (bounded); concurrency test not a deterministic RED
- Task 16: minor (deferred): generate uses retries=0 (one transient failure → pending); retry_pending aborts on a corrupt pending call load
- Task 17: minor (deferred): test_start_blocked_until_startup_health_done only checks status level (block is JS-side)
- Task 17: minor (deferred): quiet cue can fire 45 s into a call where nobody spoke (per spec)
- Task 17: minor (deferred): report outcomes not fed to HealthMonitor
- Task 18: minor (deferred): replay duplicates App wiring (drift risk) — refactor candidate; auth_check/on_result omitted in replay
- Task 18: minor (deferred): no tests for WAV path, deep timeline line, usage subcommand, no-sleep fast mode; speed not validated in run_replay
- Task 18: minor (deferred): load_script accepts inf/huge t (replay would spin)
- Task 19: minor (deferred): resource_root switches wholesale to exe dir if config/settings.yaml present (no per-folder fallback); spec silently skips packages failing collection; console=True window
- Live dashboard: the spike scripts (spike_stt, spike_make_call) were deleted; docs/superpowers/spikes/2026-11-27-stt-spike.md is the only record of the speech-engine choice

## Live dashboard (feat/live-dashboard)

Deferred minors from the per-task reviews (still open) and the final-review items deferred by Ruling R8. Items fixed in the final fix wave are left out.

- Task 2: minor (deferred): no RED run (tests and code written together; process note)
- Task 2: minor (deferred): SpeechEvent.start = chunk time the text first appears (lags speech onset by decode latency)
- Task 2: minor (deferred): flush() doesn't reset _start (harmless; accept() resets it)
- Task 3: minor (deferred): collapse_repeats normalises whitespace and strips trailing commas on all text (per brief, untested)
- Task 3: minor (deferred): _key strips all non-word chars (E-101/E101 equal; empty-key tokens collapse); thin coverage (case-differing repeats, end runs, multi-token filler "um uh" kept); PEP8 blank lines in test
- Task 4: minor (deferred): on_lag from two decode threads can arrive out of order (narrow; UI may stick on a stale lag)
- Task 4: minor (deferred): any reader exception is treated as a device change (a WavFileSource then replays from the start); a decode error also shows "Audio device changed"
- Task 4: minor (deferred): _client_partial not cleared if the client decode thread crashes
- Task 4: minor (deferred): test gaps — stream reuse after a mid-line recovery, echo test gating on first partial, parallel test doesn't overlap lines
- Task 5: minor (deferred): TurnGate.force/_forced dead after T7; coverage gaps (job exception, connect/recheck failure ends, deep cancel end, concurrent answer_now); no RED captured; KB query ignores partial client text
- Task 6: minor (deferred): set_partial/set_speaking/add_segment/set_lag not gated on mode; Python banker's rounding vs JS Math.round at .5; mark_sent negative n; second start of same kind replaces first in busy; test imports tests.brain.test_report.REPORT; late-end test covers show_post_call not end_call
- Task 6: minor (deferred): same-kind overlap shares _saw (cannot happen today: answer is busy-guarded, deep is single-flight)
- Task 7: minor (deferred): needs_deeper/auto tests assert deep_calls==0 immediately (timing-weak); _on_activity/_on_needs_deeper gen check without _state_lock; no engine-reuse-across-calls test; no stale needs_deeper test; store write under _seg_lock; test_deep flake under load (pre-existing)
- Task 8: minor (deferred): setInterval stubbed so tick/rebase untested; no tests for failed-call re-enable, auto-scroll, post_call with busy; strip-listen pill always green in transcript-only
- Task 9: minor (deferred): EnergyDetector duplicated in tests/fakes/audio.py and tests/audio/test_live_pipeline.py; build smoke ran into the scratchpad (a stale exe locked dist/)
- Final review (R8): evaluate_js is pushed from pipeline threads under _seg_lock — move UI pushes to one coalescing UI thread
- Final review (R8): speech model download has no progress display and no resume
- Final review (R8): Think deeper has no spinner on its own control (the strip shows it)
- Final review (R8): strip "Claude didn't answer" lacks red styling and the spec's "— retrying" wording
- Final review (R8): answer `start` activity sends the first-attempt text only; a respawn's seed is not reported, and retries fold into one start/end (visibility gap vs "What Claude saw")
- Final review (R8): commit 767592f is not green alone (imports tests.fakes.audio added in 512f2eb); squash-merge avoids a broken bisect point
- Final fix wave: the reader/decoder split was verified with a simulated 60 ms device buffer, not on a real microphone; check a live call's log for "transcription backlog full" and the lag pill
- Final fix wave: replay keeps _Replayer._request_deep (what pressing Think deeper does) although the replay driver never presses it
