"""Wiring and lifecycle: startup health check, start/end call, live transcript."""
from __future__ import annotations

import logging
import threading
import wave
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from oncall_copilot.audio.capture import AudioFrame, AudioSource, WasapiCapture
from oncall_copilot.audio.pipeline import DEVICE_NOTICE, TranscriptPipeline
from oncall_copilot.audio.vad import SileroDetector
from oncall_copilot.brain.claude_cli import ClaudeCli
from oncall_copilot.brain.health import HealthMonitor, HealthStatus, Level, check_startup
from oncall_copilot.brain.usage import UsageLog
from oncall_copilot.config import Settings
from oncall_copilot.session.models import CallSession, Segment, Speaker
from oncall_copilot.session.store import CallStore
from oncall_copilot.stt import make_transcriber
from oncall_copilot.stt.base import Transcriber
from oncall_copilot.ui.model import PanelModel

_log = logging.getLogger(__name__)
SPEECH_UNAVAILABLE = "Speech model unavailable"
LOADING_SPEECH = "Loading speech model..."
AUDIO_UNAVAILABLE = "Audio unavailable"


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
        transcriber_factory: Callable[[Settings], Transcriber] = make_transcriber,
        detector_factory: Callable[[], object] | None = None,
        vocab_hint: str = "",
    ):
        self.settings = settings
        self.model = model or PanelModel()
        self.store = store or CallStore(settings.paths.data_dir)
        self._health_fn = health_fn
        self._cli = cli
        self._monitor: HealthMonitor | None = None
        self._sources_factory = sources_factory
        self._transcriber_factory = transcriber_factory
        self._detector_factory = detector_factory or (
            lambda: SileroDetector(settings.vad.threshold))
        self._vocab = vocab_hint
        self._transcriber: Transcriber | None = None
        self._stt_lock = threading.Lock()
        self._call_lock = threading.Lock()
        self._cs: CallSession | None = None
        self._pipeline: TranscriptPipeline | None = None
        self._fix_cue: str | None = None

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
            if self._health_fn is None:
                self._monitor = HealthMonitor(self._get_cli(), self.settings, self._on_health_change)
                if self._cs is None:
                    self._monitor.start_idle()

        t = threading.Thread(target=health, name="startup-health", daemon=True)
        t.start()
        # Preload after the health check: the native model load can hold the GIL
        # long enough to starve the check's subprocess into a timeout.
        threading.Thread(target=lambda: (t.join(), self._get_transcriber()),
                         name="stt-preload", daemon=True).start()
        return t

    def _on_health_change(self, st: HealthStatus) -> None:
        self.model.set_health(st)
        if st.level is Level.GREEN and self._fix_cue is not None:
            if self.model.to_view()["cue"] == self._fix_cue:
                self.model.set_cue(None)
            self._fix_cue = None

    def _get_transcriber(self) -> Transcriber | None:
        with self._stt_lock:
            if self._transcriber is None:
                try:
                    self._transcriber = self._transcriber_factory(self.settings)
                except Exception:
                    _log.exception("speech model failed to load")
            return self._transcriber

    # -- call lifecycle --------------------------------------------------------
    def start_call(self, ticket_context: str = "") -> None:
        with self._call_lock:
            if self._cs is not None:
                return
            if self._monitor is not None:
                self._monitor.stop()
            cs = self.store.new_call(ticket_context)
            self._cs = cs
            self.model.start_call()
        # The model load can take a long time: do it outside the lock so End call works.
        if self._transcriber is None:
            self.model.set_cue(LOADING_SPEECH)
        transcriber = self._get_transcriber()
        with self._call_lock:
            if self._cs is not cs:
                return  # call ended while the model loaded
            if transcriber is None:
                self.model.set_cue(SPEECH_UNAVAILABLE)
                return
            if self.model.to_view()["cue"] == LOADING_SPEECH:
                self.model.set_cue(None)
            sources: list[AudioSource] = []
            try:
                sources = self._make_sources(cs)
                pipeline = TranscriptPipeline(
                    sources, self._detector_factory, transcriber, self._vocab,
                    on_segment=lambda seg: self._on_segment(cs, seg),
                    on_speaking=self._on_speaking,
                    on_notice=self.model.set_cue,
                    silence_ms=self.settings.vad.silence_ms,
                    max_utterance_ms=self.settings.vad.max_utterance_ms,
                )
                pipeline.start()
                self._pipeline = pipeline
            except Exception:
                _log.exception("could not start audio capture")
                for src in sources:
                    try:
                        src.close()
                    except Exception:
                        _log.exception("source close failed")
                self.model.set_cue(AUDIO_UNAVAILABLE)

    def _make_sources(self, cs: CallSession) -> list[AudioSource]:
        def notice() -> None:
            self.model.set_cue(DEVICE_NOTICE)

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

    def _on_segment(self, cs: CallSession, seg: Segment) -> None:
        self.store.append_segment(cs, seg)
        self.model.add_segment(seg)

    def _on_speaking(self, speaker: Speaker, flag: bool) -> None:
        if speaker == "engineer":
            self.model.set_engineer_speaking(flag)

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
            if pipeline is not None:
                pipeline.stop()
            self.store.save_state(cs)
            self.model.end_call()
            if self._monitor is not None:
                self._monitor.start_idle()

    def shutdown(self) -> None:
        self.end_call()
        if self._monitor is not None:
            self._monitor.stop()
