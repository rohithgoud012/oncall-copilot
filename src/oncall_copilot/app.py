"""Wiring and lifecycle: startup health check, start/end call, live transcript."""
from __future__ import annotations

import dataclasses
import logging
import os
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator, Literal

import numpy as np

from oncall_copilot.audio.capture import _T0, AudioFrame, AudioSource, WasapiCapture
from oncall_copilot.audio.pipeline import DEVICE_NOTICE, LivePipeline
from oncall_copilot.audio.vad import SileroDetector
from oncall_copilot.brain.activity import ClaudeActivity
from oncall_copilot.brain.claude_cli import CallResult, ClaudeCli, LiveSession
from oncall_copilot.brain.deep import DeepAnalyzer
from oncall_copilot.brain.gates import gate_from_settings
from oncall_copilot.brain.health import (HealthMonitor, HealthStatus, Level, check_auth_only,
                                         check_startup)
from oncall_copilot.brain.live import GuidanceStatus, GuidanceUpdate, LiveGuide
from oncall_copilot.brain.prompts import build_live_system, build_report_system
from oncall_copilot.brain.report import ReportGenerator, generate_and_save, save_empty_call_report
from oncall_copilot.brain.schemas import DeepReply
from oncall_copilot.brain.usage import UsageLog
from oncall_copilot.config import Settings
from oncall_copilot.kb.base import KnowledgeSource, Snippet
from oncall_copilot.kb.local_bm25 import LocalBM25Source
from oncall_copilot.ui import clipboard
from oncall_copilot.session.models import CallSession, Segment, Speaker
from oncall_copilot.session.store import CallStore
from oncall_copilot.stt import ensure_speech_model, make_engine, model_dir
from oncall_copilot.stt.acquire import is_ready
from oncall_copilot.stt.base import SpeechEngine
from oncall_copilot.ui.model import PanelModel

_log = logging.getLogger(__name__)
SPEECH_UNAVAILABLE = "Speech model unavailable"
SPEECH_FIX = "Check the internet connection and restart"
SPEECH_UNAVAILABLE_CUE = f"{SPEECH_UNAVAILABLE} — {SPEECH_FIX}"  # the red line carries its fix
LOADING_SPEECH = "Loading speech model..."
PREPARING_SPEECH = "Preparing speech model…"
AUDIO_UNAVAILABLE = "Audio unavailable"
HOTKEY = "ctrl+shift+space"
TICK_S = 0.25
QUIET_CUE = "Call quiet \u2014 end it?"


def _open_path(path: Path) -> None:
    startfile = getattr(os, "startfile", None)  # Windows only
    if startfile is None:
        raise OSError("opening files is only supported on Windows")
    startfile(str(path))


def register_hotkey(callback: Callable[[], None], hotkey: str = HOTKEY,
                    add_hotkey: Callable | None = None) -> bool:
    """Bind the Help-me hotkey (settings `ui.hotkey`). A failure (no hook permission,
    no lib) is logged, never raised."""
    try:
        if add_hotkey is None:
            import keyboard
            add_hotkey = keyboard.add_hotkey
        add_hotkey(hotkey, callback)
        return True
    except Exception:
        _log.exception("could not register hotkey %s", hotkey)
        return False


def default_sources(s: Settings, on_device_change: Callable[[], None] | None = None) -> list[AudioSource]:
    return [
        WasapiCapture("client", "loopback", s.audio.loopback_device,
                      on_device_change=on_device_change),
        WasapiCapture("engineer", "mic", s.audio.mic_device,
                      on_device_change=on_device_change),
    ]


class _WavTee:
    """Wraps an AudioSource and records every frame it yields as 16 kHz mono 16-bit WAV."""

    def __init__(self, source: AudioSource, path: Path):
        self._source = source
        self.speaker = getattr(source, "speaker", None)
        self.live = getattr(source, "live", False)  # the pipeline's backlog warning needs it
        self._lock = threading.Lock()
        self._wav: wave.Wave_write | None = wave.open(str(path), "wb")
        self._wav.setnchannels(1)
        self._wav.setsampwidth(2)
        self._wav.setframerate(16000)

    def frames(self) -> Iterator[AudioFrame]:
        for frame in self._source.frames():
            pcm16 = (np.clip(frame.pcm, -1.0, 1.0) * 32767).astype("<i2")
            with self._lock:
                if self._wav is not None:
                    self._wav.writeframes(pcm16.tobytes())
            yield frame

    def close(self) -> None:
        try:
            self._source.close()
        finally:
            with self._lock:
                if self._wav is not None:
                    self._wav.close()
                    self._wav = None


class _BackgroundKb:
    """The knowledge index, built once on a background thread. Searches return nothing
    until it is ready, so neither Start call nor a live turn ever waits on indexing."""

    def __init__(self, build: Callable[[], KnowledgeSource]):
        self._src: KnowledgeSource | None = None
        self.ready = threading.Event()
        threading.Thread(target=self._run, args=(build,), name="kb-index", daemon=True).start()

    def _run(self, build: Callable[[], KnowledgeSource]) -> None:
        try:
            self._src = build()
        except Exception:
            _log.exception("knowledge index failed; guidance runs without it")
        finally:
            self.ready.set()

    def search(self, query: str, k: int = 3) -> list[Snippet]:
        src = self._src
        return list(src.search(query, k)) if src is not None else []


class App:
    def __init__(
        self,
        settings: Settings,
        *,
        model: PanelModel | None = None,
        store: CallStore | None = None,
        cli: ClaudeCli | None = None,
        health_fn: Callable[[], HealthStatus] | None = None,
        sources_factory: Callable[[Settings], list[AudioSource]] | None = None,
        engine_factory: Callable[[Settings], SpeechEngine] = make_engine,
        detector_factory: Callable[[], object] | None = None,
        root: Path | None = None,
        kb: KnowledgeSource | None = None,
        live_session_factory: Callable[[], LiveSession] | None = None,
        auth_check: Callable[[], HealthStatus] | None = None,
        model_fetch: Callable[[str, Path], Path] | None = None,
    ):
        self.settings = settings
        self.model = model or PanelModel()
        self.store = store or CallStore(settings.paths.data_dir)
        self._health_fn = health_fn
        self._cli = cli
        self._monitor: HealthMonitor | None = None
        self._sources_factory = sources_factory
        self._engine_factory = engine_factory
        self._detector_factory = detector_factory or (
            lambda: SileroDetector(settings.vad.threshold))
        self._model_fetch = model_fetch  # None: never fetch (tests, replay)
        self._engine: SpeechEngine | None = None
        self._stt_lock = threading.Lock()
        self._call_lock = threading.Lock()
        self._cs: CallSession | None = None
        self._pipeline: LivePipeline | None = None
        # Guards the transcript append + panel/guide hand-off against Answer's snapshot.
        # Never held while taking _call_lock; only leaf locks (model, guide) are taken inside.
        self._seg_lock = threading.Lock()
        self._partials: dict[Speaker, str] = {}
        self._fix_cue: str | None = None
        # live guidance (needs `root` for prompts and the knowledge folder; else transcript-only)
        self._root = Path(root) if root is not None else None
        self._kb = kb
        self._kb_lock = threading.Lock()
        self._live_session_factory = live_session_factory
        self._auth_check = auth_check
        self._live_system: str | None = None
        self._state_lock = threading.RLock()  # CaseState is shared with LiveGuide's worker
        self._call_gen = 0                   # bumped on start and end: drops late results
        self._guide: LiveGuide | None = None
        self._deep: DeepAnalyzer | None = None
        self._tick_stop = threading.Event()
        self._tick_thread: threading.Thread | None = None
        self._client_speaking = False
        # post-call view and end-call suggestion
        self._clipboard: Callable[[str], None] = clipboard.copy_text
        self._opener: Callable[[Path], None] = _open_path
        self._post_cs: CallSession | None = None        # the call the post-call view belongs to
        self._post_snapshot: CallSession | None = None  # its state as of End call
        self._reporting: set[str] = set()
        self._report_gen: ReportGenerator | None = None
        self._last_speech = time.monotonic()
        self._quiet_shown = False
        self._quiet_stop = threading.Event()

    # -- startup -------------------------------------------------------------
    def _get_cli(self) -> ClaudeCli:
        if self._cli is None:
            log = UsageLog(Path(self.settings.paths.data_dir) / "usage.jsonl")
            self._cli = ClaudeCli(self.settings.claude.cli, log)
        return self._cli

    def _check_health(self) -> HealthStatus:
        if self._health_fn is not None:
            return self._health_fn()
        return check_startup(self._get_cli(), self.settings)

    def startup(self) -> threading.Thread:
        """Run the health check and preload the speech model on background threads."""
        if self._root is not None:
            self._get_kb()  # start indexing the knowledge folder now, off the call path

        def health() -> None:
            try:
                st = self._check_health()
            except Exception:
                _log.exception("health check failed")
                st = HealthStatus(Level.RED, "Health check failed", "Restart the app")
            self.model.set_health(st)
            _log.info("startup health: %s %s", st.level.value, st.message)
            if st.level is not Level.GREEN and st.fix:
                self._fix_cue = st.fix
                if self._cs is None:
                    self.model.set_cue(st.fix)
            elif self._fix_cue is not None:
                if self.model.to_view()["cue"] == self._fix_cue:
                    self.model.set_cue(None)
                self._fix_cue = None
            if st.level is Level.GREEN:
                self._retry_queued_reports()
            if self._health_fn is None:
                self._monitor = HealthMonitor(self._get_cli(), self.settings, self._on_health_change)
                if self._cs is None:
                    self._monitor.start_idle()

        t = threading.Thread(target=health, name="startup-health", daemon=True)
        t.start()
        # Preload after the health check: the native model load can hold the GIL
        # long enough to starve the check's subprocess into a timeout.
        threading.Thread(target=lambda: (t.join(), self._get_engine()),
                         name="stt-preload", daemon=True).start()
        return t

    def _on_health_change(self, st: HealthStatus) -> None:
        self.model.set_health(st)
        if st.level is Level.GREEN and self._fix_cue is not None:
            if self.model.to_view()["cue"] == self._fix_cue:
                self.model.set_cue(None)
            self._fix_cue = None

    def _prepare_model(self) -> None:
        """First run: fetch the speech model into data_dir/models if it is missing."""
        if self._model_fetch is None or is_ready(model_dir(self.settings)):
            return
        if self._fix_cue is None:  # never hide the red "fix this" line
            self.model.set_cue(PREPARING_SPEECH)
        try:
            ensure_speech_model(self.settings, self._model_fetch)
        except Exception:
            _log.exception("speech model download failed")
            if self._fix_cue is None:
                self.model.set_cue(SPEECH_UNAVAILABLE_CUE)
            return
        if self.model.to_view()["cue"] == PREPARING_SPEECH:
            self.model.set_cue(None)

    def _get_engine(self) -> SpeechEngine | None:
        with self._stt_lock:
            if self._engine is None:
                self._prepare_model()
                try:
                    self._engine = self._engine_factory(self.settings)
                except Exception:
                    _log.exception("speech model failed to load")
            return self._engine

    # -- call lifecycle --------------------------------------------------------
    def start_call(self, ticket_context: str = "") -> None:
        with self._call_lock:
            if self._cs is not None:
                return
            self._post_cs = self._post_snapshot = None  # leaving the post-call view
            if self._monitor is not None:
                self._monitor.stop()
            cs = self.store.new_call(ticket_context)
            self._cs = cs
            self.model.start_call()
        # The model load can take a long time: do it outside the lock so End call works.
        if self._engine is None:
            self.model.set_cue(LOADING_SPEECH)
        engine = self._get_engine()
        with self._call_lock:
            if self._cs is not cs:
                return  # call ended while the model loaded
            if engine is None:
                self.model.set_cue(SPEECH_UNAVAILABLE_CUE)
                self.model.set_guidance_off(True)  # no guide will start: Answer can't work
                return
            if self.model.to_view()["cue"] == LOADING_SPEECH:
                self.model.set_cue(None)
            sources: list[AudioSource] = []
            try:
                sources = self._make_sources(cs)
                with self._seg_lock:
                    self._partials.clear()
                pipeline = LivePipeline(
                    sources, engine,
                    on_partial=lambda sp, t: self._on_partial(cs, sp, t),
                    on_segment=lambda seg: self._on_segment(cs, seg),
                    on_speaking=self._on_speaking,
                    on_notice=self.model.set_notice,
                    on_lag=self.model.set_lag,
                    lag_now=lambda: time.monotonic() - _T0,
                    detector_factory=self._detector_factory,
                )
                self._start_guidance(cs, ticket_context)  # before capture: no opening words lost
                pipeline.start()
                self._pipeline = pipeline
                self._start_quiet_watch(cs)
            except Exception:
                _log.exception("could not start audio capture")
                self._stop_guidance()
                for src in sources:
                    try:
                        src.close()
                    except Exception:
                        _log.exception("source close failed")
                self.model.set_cue(AUDIO_UNAVAILABLE)
                self.model.set_guidance_off(True)

    def _make_sources(self, cs: CallSession) -> list[AudioSource]:
        def notice() -> None:
            self.model.set_notice(DEVICE_NOTICE)

        if self._sources_factory is not None:
            sources = self._sources_factory(self.settings)
        else:
            sources = default_sources(self.settings, notice)
        if self.settings.audio.keep_audio:
            folder = self.store.call_dir(cs.call_id)
            tees: list[AudioSource] = []
            try:
                for i, src in enumerate(sources):
                    name = getattr(src, "speaker", None) or f"source{i}"
                    tees.append(_WavTee(src, folder / f"{name}.wav"))
            except Exception:
                for tee in tees:
                    tee.close()
                for src in sources:
                    src.close()
                raise
            sources = tees
        return sources

    def _on_partial(self, cs: CallSession, speaker: Speaker, text: str) -> None:
        with self._seg_lock:
            if self._cs is not cs:
                return  # a straggling channel thread from an ended call
            self._partials[speaker] = text
            self.model.set_partial(speaker, text)

    def _on_segment(self, cs: CallSession, seg: Segment) -> None:
        with self._seg_lock:
            self.store.append_segment(cs, seg)  # always kept in its own call's transcript
            if self._cs is not cs:
                return  # call ended: the panel (maybe a newer call) and guide never see it
            self._partials[seg.speaker] = ""
            self.model.add_segment(seg)
            guide = self._guide
            if guide is not None:
                guide.on_segment(seg)

    def _on_speaking(self, speaker: Speaker, flag: bool) -> None:
        self._last_speech = time.monotonic()
        self.model.set_speaking(speaker, flag)
        if speaker == "client":
            self._client_speaking = flag

    def wait_until_done(self, timeout: float | None = None) -> None:
        """Block until WAV-backed sources are exhausted and transcribed (tests, replay)."""
        if self._pipeline is not None:
            self._pipeline.wait_until_done(timeout)

    def end_call(self) -> None:
        with self._call_lock:
            cs, pipeline = self._cs, self._pipeline
            if cs is None:
                return
            self._cs = self._pipeline = None
            self._quiet_stop.set()
            self._stop_guidance()  # first: late live/deep results are now dropped
            if pipeline is not None:
                pipeline.stop()    # joins its workers: the transcript is final after this
            with self._state_lock:
                self.store.save_state(cs)
                # The report is written from this snapshot, not from state a late reply may touch.
                snap = dataclasses.replace(cs, segments=list(cs.segments),
                                           state=cs.state.model_copy(deep=True),
                                           ended_at=datetime.now())
            self._post_cs, self._post_snapshot = cs, snap
            self.model.show_post_call()
            if self._monitor is not None:
                self._monitor.start_idle()
            self._start_report(snap)

    # -- post-call view ------------------------------------------------------------
    def _get_report_gen(self) -> ReportGenerator:
        if self._report_gen is None:
            self._report_gen = ReportGenerator(self._get_cli(), self.settings,
                                               build_report_system(self._root))
        return self._report_gen

    def _start_report(self, snap: CallSession) -> None:
        """Called under the call lock; the Claude call runs on its own thread."""
        self._reporting.add(snap.call_id)
        try:
            self.store.mark_report_pending(snap.call_id)  # survives an app exit mid-report
        except Exception:
            _log.exception("could not queue report")
        threading.Thread(target=self._report_worker, args=(snap,), name="report",
                         daemon=True).start()

    def _report_worker(self, snap: CallSession) -> None:
        report = None
        try:
            if not snap.segments:  # nothing was said: stub report, no tokens
                report = save_empty_call_report(snap, self.store)
            elif self._guidance_available():  # same condition: a root and a usable Claude CLI
                report = generate_and_save(self._get_report_gen(), snap, self.store)
        except Exception:
            _log.exception("report generation failed")
        with self._call_lock:
            self._reporting.discard(snap.call_id)
            if self._post_cs is None or self._post_cs.call_id != snap.call_id:
                return  # the post-call view moved on: late result dropped
            if report is not None:
                self.model.set_report(report)
            else:
                self.model.set_report_pending(True)

    def _retry_queued_reports(self) -> None:
        """Startup: generate reports queued by earlier calls. Costs nothing when none are queued."""
        try:
            if not self._guidance_available() or not self.store.pending_reports():
                return
        except Exception:
            _log.exception("could not read the report queue")
            return
        threading.Thread(target=self._retry_worker, name="report-retry", daemon=True).start()

    def _retry_worker(self) -> None:
        try:
            for call_id in self.store.pending_reports():
                with self._call_lock:
                    if call_id in self._reporting or (self._cs and self._cs.call_id == call_id):
                        continue  # being written right now
                    self._reporting.add(call_id)
                try:
                    cs = self.store.load(call_id)
                    report = generate_and_save(self._get_report_gen(), cs, self.store)
                except Exception:
                    _log.exception("queued report failed for %s", call_id)
                    report = None
                with self._call_lock:
                    self._reporting.discard(call_id)
                    # the panel is only touched when this call is the one on screen
                    if (report is not None and self._post_cs is not None
                            and self._post_cs.call_id == call_id):
                        self.model.set_report(report)
        except Exception:
            _log.exception("report retry failed")

    def generate_report(self) -> None:
        """The Generate report button: retry for the call shown in the post-call view."""
        with self._call_lock:
            snap = self._post_snapshot
            if snap is None or snap.call_id in self._reporting:
                return
            self._reporting.add(snap.call_id)
            self.model.set_report_pending(False)  # back to "Writing report..."
        threading.Thread(target=self._report_worker, args=(snap,), name="report",
                         daemon=True).start()

    def dismiss_post_call(self) -> None:
        """The Done button: back to idle."""
        with self._call_lock:
            if self._cs is not None or self.model.mode != "post_call":
                return
            self._post_cs = self._post_snapshot = None
            self.model.end_call()

    def copy(self, kind: Literal["email", "ticket_note"]) -> bool:
        if kind not in ("email", "ticket_note"):
            return False
        text = self.model.to_view()["post"][kind]
        if not text:
            return False
        try:
            self._clipboard(text)
            return True
        except Exception:
            _log.exception("clipboard copy failed")
            return False

    def open_call_folder(self) -> None:
        cs = self._post_cs
        if cs is None:
            return
        try:
            self._opener(self.store.call_dir(cs.call_id))
        except Exception:
            _log.exception("could not open call folder")

    # -- end-call suggestion ---------------------------------------------------------
    def _start_quiet_watch(self, cs: CallSession) -> None:
        stop = self._quiet_stop = threading.Event()
        self._last_speech = time.monotonic()
        self._quiet_shown = False

        def loop() -> None:
            while not stop.wait(TICK_S):
                if self._cs is not cs:
                    return
                try:
                    self._quiet_check(time.monotonic())
                except Exception:
                    _log.exception("quiet check failed")

        threading.Thread(target=loop, name="quiet-watch", daemon=True).start()

    def _quiet_check(self, now: float) -> None:
        """Suggest ending after a long silence on both channels; never ends the call."""
        if self._cs is None or self.model.mode != "live":
            return
        if self._client_speaking or self.model.engineer_speaking:
            self._last_speech = now
        quiet = now - self._last_speech >= self.settings.timers.end_call_suggest_s
        if quiet and not self._quiet_shown:
            self._quiet_shown = True
            self.model.set_cue(QUIET_CUE)
        elif not quiet and self._quiet_shown:
            self._quiet_shown = False
            if self.model.to_view()["cue"] == QUIET_CUE:
                self.model.set_cue(None)

    # -- live guidance -----------------------------------------------------------
    def _guidance_available(self) -> bool:
        return self._root is not None and (
            self._live_session_factory is not None or self._cli is not None
            or self._health_fn is None)

    def _get_live_system(self) -> str:
        if self._live_system is None:
            self._live_system = build_live_system(self._root)
        return self._live_system

    def _get_kb(self) -> KnowledgeSource:
        """Never blocks: the first call starts the one background build."""
        with self._kb_lock:
            if self._kb is None:
                folder = self._root / "knowledge"
                self._kb = _BackgroundKb(lambda: LocalBM25Source(folder))
            return self._kb

    def _make_live_session(self) -> LiveSession:
        if self._live_session_factory is not None:
            return self._live_session_factory()
        return LiveSession(self._get_cli(), system=self._get_live_system(),
                           stage=self.settings.claude.stages["live"])

    def _auth(self) -> HealthStatus:
        if self._auth_check is not None:
            return self._auth_check()
        return check_auth_only(self._get_cli())

    def _start_guidance(self, cs: CallSession, ticket: str) -> None:
        """Called under the call lock once capture runs: never blocks the audio."""
        if self.model.to_view()["transcript_only"] or not self._guidance_available():
            self.model.set_transcript_only(True)
            return
        try:
            gate = gate_from_settings(self.settings.gates)
            self._call_gen += 1
            gen = self._call_gen
            guide = LiveGuide(
                self._make_live_session, gate, self._get_kb(), cs.state, self.settings,
                on_update=lambda u: self._on_guidance(gen, u),
                on_status=lambda st: self._on_guidance_status(gen, st),
                on_needs_deeper=lambda: self._on_needs_deeper(gen),
                on_result=self._on_live_result,
                auth_check=self._auth, state_lock=self._state_lock,
                on_activity=lambda a: self._on_activity(gen, a))
            deep_system = (self._root / "prompts" / "deep_troubleshoot.md").read_text(
                encoding="utf-8").strip()
            self._deep = DeepAnalyzer(self._get_cli(), self.settings, deep_system,
                                      lambda r: self._on_deep_done(gen, r),
                                      on_activity=lambda a: self._on_activity(gen, a))
        except Exception:
            _log.exception("live guidance unavailable; transcript-only")
            self.model.set_transcript_only(True)
            return
        self._guide = guide
        threading.Thread(target=self._begin_guidance, args=(gen, guide, ticket),
                         name="guide-begin", daemon=True).start()

    def _begin_guidance(self, gen: int, guide: LiveGuide, ticket: str) -> None:
        try:
            ok = False
            st = self._auth()
            if st.level is not Level.RED:
                ok = guide.begin(ticket)
            elif gen == self._call_gen:
                self.model.set_health(st)  # dot and fix text must show guidance is off
                if st.fix:
                    self.model.set_cue(st.fix)
            if gen != self._call_gen:
                return
            if not ok and not guide.paused:
                # auth failed before any session existed: transcript-only, nothing to recheck
                self.model.set_transcript_only(True)
                guide.end()
                return
            # begin() False after a failed pre-warm leaves the guide paused; the tick loop
            # keeps rechecking, so guidance can still resume mid-call.
            self._tick_stop.clear()
            t = threading.Thread(target=self._tick_loop, args=(gen, guide), name="guide-tick",
                                 daemon=True)
            self._tick_thread = t
            t.start()
        except Exception:
            _log.exception("guidance start failed")

    def _tick_loop(self, gen: int, guide: LiveGuide) -> None:
        """The only caller of guide.tick() (it is not re-entrant) and of recheck()."""
        recheck_s = self.settings.timers.offline_recheck_s
        next_recheck: float | None = None
        while not self._tick_stop.wait(TICK_S):
            if gen != self._call_gen:
                return
            try:
                if guide.paused:
                    mono = time.monotonic()
                    if next_recheck is None:
                        next_recheck = mono + recheck_s
                    elif mono >= next_recheck:
                        next_recheck = None
                        guide.recheck()
                    continue
                next_recheck = None
                guide.tick(time.monotonic() - _T0,  # same time base as segment times
                           self.model.engineer_speaking, self._client_speaking)
            except Exception:
                _log.exception("guidance tick failed")

    def _stop_guidance(self) -> None:
        with self._state_lock:
            self._call_gen += 1  # late results from the ended call are dropped
        self._tick_stop.set()
        guide, self._guide = self._guide, None
        deep, self._deep = self._deep, None
        if guide is not None:
            guide.end()
        if deep is not None:
            deep.cancel()
        t, self._tick_thread = self._tick_thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=1.0)

    def _on_guidance(self, gen: int, u: GuidanceUpdate) -> None:
        with self._state_lock:
            if gen == self._call_gen:
                self.model.apply_guidance(u)

    def _on_guidance_status(self, gen: int, st: GuidanceStatus) -> None:
        if gen == self._call_gen:
            self.model.apply_status(st)

    def _on_needs_deeper(self, gen: int) -> None:
        if gen == self._call_gen:
            self.model.set_deeper_hint(True)  # a hint only: Sonnet runs when the engineer asks

    def _on_activity(self, gen: int, a: ClaudeActivity) -> None:
        if gen == self._call_gen:
            self.model.claude_activity(a)

    def _on_live_result(self, res: CallResult) -> None:
        if self._monitor is not None:
            self._monitor.report(res)

    def _request_deep(self) -> bool:
        cs, deep = self._cs, self._deep
        if cs is None or deep is None:
            return False
        last20 = list(cs.segments[-20:])
        query = " ".join(sg.text for sg in last20 if sg.speaker == "client")[-400:]
        snippets: list[Snippet] = []
        if query:
            try:
                snippets = list(self._get_kb().search(query, 3))
            except Exception:
                _log.exception("kb search failed")
        with self._state_lock:
            return deep.request(cs.state, last20, snippets, time.monotonic())

    def _on_deep_done(self, gen: int, reply: DeepReply) -> None:
        cs = self._cs
        if cs is None or gen != self._call_gen:
            return
        with self._state_lock:
            if gen != self._call_gen:
                return
            cs.state.merge_deep(reply)
            self.model.apply_deep(reply)  # under the generation check
            guide = self._guide
        if guide is not None:
            guide.note_deep(reply)  # later Haiku turns build on it (one compact line)

    # -- panel / hotkey actions --------------------------------------------------
    def answer_now(self) -> None:
        guide = self._guide
        if guide is None:
            return
        with self._seg_lock:  # lines and partials the turn carries are exactly those marked sent
            n = self.model.transcript_len()
            if guide.answer_now(dict(self._partials)):
                self.model.mark_sent(n)

    def think_deeper(self) -> None:
        self._request_deep()

    def mark_asked(self, text: str) -> None:
        cs = self._cs
        if cs is not None:
            with self._state_lock:
                cs.state.mark_asked(text)
        self.model.mark_asked(text)

    def shutdown(self) -> None:
        self.end_call()
        if self._monitor is not None:
            self._monitor.stop()
