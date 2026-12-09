"""Headless replay: run the live pipeline (gates, Haiku turns, deep, report) on a recorded call.

Input is a script JSON, a saved call folder (``transcript.jsonl``) or a client/engineer WAV
pair. The same ``LiveGuide``/``DeepAnalyzer``/``ReportGenerator`` the app uses are driven from
a virtual clock, so prompts, playbooks and model tiers can be tuned without a live call.
A ``TurnGate`` plays the engineer: whenever it says a turn is due, replay presses Answer.
As in the app, Haiku's needs_deeper only shows as a HINT line: Sonnet is never started for it.
Each replay writes its own usage log, so the "Tokens" section covers only that replay.
"""
from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

from oncall_copilot.brain.claude_cli import ClaudeCli, LiveSession
from oncall_copilot.brain.deep import DeepAnalyzer
from oncall_copilot.brain.gates import gate_from_settings
from oncall_copilot.brain.live import GuidanceStatus, GuidanceUpdate, LiveGuide
from oncall_copilot.brain.prompts import build_live_system, build_report_system
from oncall_copilot.brain.report import ReportGenerator, render_markdown
from oncall_copilot.brain.schemas import DeepReply
from oncall_copilot.brain.usage import UsageLog, format_report, summarize
from oncall_copilot.audio.capture import WavFileSource
from oncall_copilot.audio.pipeline import LivePipeline
from oncall_copilot.audio.vad import SileroDetector
from oncall_copilot.config import Settings, StageCfg, resource_root
from oncall_copilot.kb.local_bm25 import LocalBM25Source
from oncall_copilot.session.models import CallSession, Segment
from oncall_copilot.stt import ensure_speech_model, make_engine
from oncall_copilot.stt.base import SpeechEngine

TICK_S = 0.25            # virtual-clock step between tick() calls
WORDS_PER_S = 2.5        # script lines carry only a start time; duration is estimated
TAIL_S = 10.0            # keep ticking after the last line so the final turn can fire
_WAIT_S = 180.0


# -- input loading -----------------------------------------------------------------------
def load_script(path: Path) -> list[Segment]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{Path(path).name}: a script must be a JSON list of lines")
    segs = []
    for i, r in enumerate(rows, 1):
        try:
            t = float(r["t"])
            text = str(r["text"])
            speaker = r["speaker"]
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"{Path(path).name}: line {i} needs numeric t, speaker and text "
                             f"({type(e).__name__}: {e})") from None
        if speaker not in ("client", "engineer") or not text.strip():
            raise ValueError(f"{Path(path).name}: line {i} needs speaker client|engineer and text")
        segs.append(Segment(speaker, t, t + max(1.0, len(text.split()) / WORDS_PER_S), text))
    return segs


def load_call_dir(path: Path) -> tuple[list[Segment], str]:
    segs = []
    for line in (Path(path) / "transcript.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            segs.append(Segment(**json.loads(line)))
    ticket = ""
    try:
        meta = json.loads((Path(path) / "meta.json").read_text(encoding="utf-8"))
        ticket = meta.get("ticket_context", "")
    except (OSError, ValueError):
        pass
    return segs, ticket


def transcribe_wavs(client: Path, engineer: Path, s: Settings,
                    engine: SpeechEngine | None = None) -> list[Segment]:
    """Run a WAV pair through the real VAD + streaming speech pipeline."""
    if engine is None:
        ensure_speech_model(s)  # first run: download the model, as the app does
        engine = make_engine(s)
    segs: list[Segment] = []
    pipe = LivePipeline(
        [WavFileSource(client, "client"), WavFileSource(engineer, "engineer")],
        engine,
        on_partial=lambda *_: None, on_segment=segs.append,
        on_speaking=lambda *_: None, on_notice=lambda _m: None,
        detector_factory=lambda: SileroDetector(s.vad.threshold))
    pipe.start()
    pipe.wait_until_done()
    pipe.stop()
    return sorted(segs, key=lambda g: (g.speaker, g.start))


# -- the driver ---------------------------------------------------------------------------
def _mmss(t: float) -> str:
    t = max(0, int(t))
    return f"{t // 60:02d}:{t % 60:02d}"


def _with_live_model(s: Settings, model: str) -> Settings:
    live = s.claude.stages["live"]
    stage = StageCfg(model, live.effort, live.timeout_s)  # raises ValueError for opus etc.
    stages = {**s.claude.stages, "live": stage}
    return s.model_copy(update={"claude": s.claude.model_copy(update={"stages": stages})})


class _Replayer:
    def __init__(self, s: Settings, root: Path, cli: ClaudeCli, speed: str):
        self.s, self.cli, self.speed = s, cli, speed
        self.clock = 0.0
        self.timeline: list[str] = []
        self.segs: list[Segment] = []
        self._all: list[Segment] = []
        self.state_lock = threading.RLock()
        self.cs = CallSession(call_id="replay", started_at=datetime.now())
        self.deep = DeepAnalyzer(
            cli, s, (root / "prompts" / "deep_troubleshoot.md").read_text(encoding="utf-8").strip(),
            self._on_deep_done)
        self.kb = LocalBM25Source(root / "knowledge")
        live_system = build_live_system(root)
        self.gate = gate_from_settings(s.gates)  # the simulated engineer's "time to answer"
        self.guide = LiveGuide(
            lambda: LiveSession(cli, system=live_system, stage=s.claude.stages["live"]),
            self.gate, self.kb, self.cs.state, s,
            on_update=self._on_update, on_status=self._on_status,
            on_needs_deeper=self._hint_deep, on_result=lambda _r: None,
            state_lock=self.state_lock)

    def _log(self, kind: str, text: str) -> None:
        self.timeline.append(f"[{_mmss(self.clock)}] {kind}: {text}")

    def _on_update(self, u: GuidanceUpdate) -> None:
        line = f"SAY: {u.say or '-'} / NEXT: {u.next.text if u.next else '-'}"
        if u.cue:
            line += f" (cue: {u.cue})"
        self.timeline.append(f"[{_mmss(self.clock)}] {line}")

    def _on_status(self, st: GuidanceStatus) -> None:
        self._log("STATUS", st.message or "guidance resumed")

    def _on_deep_done(self, r: DeepReply) -> None:
        with self.state_lock:
            self.cs.state.merge_deep(r)
        self.guide.note_deep(r)  # same as the app: the next live turn carries a [DEEP] line
        hyp = "; ".join(h.text for h in r.hypotheses) or "-"
        self._log("DEEP", f"{hyp} / STEPS: {'; '.join(r.next_steps) or '-'}")

    def _hint_deep(self) -> None:
        # Same as the app: needs_deeper only lights the hint; Sonnet runs when pressed.
        self._log("HINT", "Claude suggests: Think deeper")

    def _request_deep(self) -> None:
        """What pressing Think deeper does (the replay driver never presses it)."""
        last20 = self.segs[-20:]
        query = " ".join(sg.text for sg in last20 if sg.speaker == "client")[-400:]
        snippets: list = []
        if query:
            try:
                snippets = list(self.kb.search(query, 3))
            except Exception:  # noqa: BLE001 - same as the app: a KB error must not stop the call
                pass
        with self.state_lock:
            self.deep.request(self.cs.state, last20, snippets, self.clock)

    def _speaking(self, speaker: str, t: float) -> bool:
        return any(sg.speaker == speaker and sg.start <= t < sg.end for sg in self._all)

    def _advance_to(self, target: float) -> None:
        while self.clock < target - 1e-9:
            self.clock = min(self.clock + TICK_S, target)
            ready = self.gate.ready(self.clock, self._speaking("engineer", self.clock),
                                    self._speaking("client", self.clock))
            if ready and self.guide.answer_now({}):
                self.gate.mark_fired(self.clock)
            if self.speed == "realtime":
                time.sleep(TICK_S)
            else:  # fast: wait for the turn to finish instead of sleeping
                self.guide.wait_idle(_WAIT_S)
                self.deep.wait(_WAIT_S)

    def run(self, segs: list[Segment], ticket: str) -> None:
        self._all = list(segs)
        if not self.guide.begin(ticket):
            self._log("STATUS", "guidance unavailable (Claude pre-warm failed)")
        for seg in segs:
            self._advance_to(seg.end)  # a line reaches the guide when it finishes
            self.cs.segments.append(seg)
            self.segs.append(seg)
            self.guide.on_segment(seg)
        self._advance_to(self.clock + TAIL_S)
        self.guide.wait_idle(_WAIT_S)
        self.deep.wait(_WAIT_S)
        self.deep.cancel()
        self.guide.end()  # last: wait_idle() would hang once the worker has taken its stop job


def run_replay(src: Path | list[Path], s: Settings, speed: Literal["fast", "realtime"],
               live_model: str | None, out_dir: Path, *, root: Path | None = None) -> Path:
    """Replay a call and write ``replay-<name>-<YYYYmmdd-HHMMSS>.md`` into ``out_dir``.

    ``src`` is a script .json, a call folder, or ``[client.wav, engineer.wav]``.
    """
    root = Path(root) if root is not None else resource_root()
    if live_model:
        s = _with_live_model(s, live_model)  # before any I/O: a bad model never reaches Claude
    srcs = [Path(p) for p in (src if isinstance(src, list) else [src])]
    ticket = ""
    if len(srcs) == 2 and all(p.suffix.lower() == ".wav" for p in srcs):
        name = srcs[0].stem
        segs = transcribe_wavs(srcs[0], srcs[1], s)
    elif len(srcs) == 1 and srcs[0].is_dir():
        name = srcs[0].name
        segs, ticket = load_call_dir(srcs[0])
    elif len(srcs) == 1 and srcs[0].suffix.lower() == ".json":
        name = srcs[0].stem
        segs = load_script(srcs[0])
    else:
        raise ValueError("replay takes a script .json, a call folder, or client.wav engineer.wav")
    segs = sorted(segs, key=lambda x: x.end)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^\w.-]+", "_", name)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = out_dir / f"replay-{safe}-{stamp}.md"
    usage_path = out_dir / f"replay-{safe}-{stamp}.usage.jsonl"
    cli = ClaudeCli(s.claude.cli, UsageLog(usage_path))

    rp = _Replayer(s, root, cli, speed)
    rp.run(segs, ticket)

    report = ReportGenerator(cli, s, build_report_system(root)).generate(
        CallSession(call_id="replay", started_at=rp.cs.started_at, ticket_context=ticket,
                    segments=list(rp.cs.segments), state=rp.cs.state))
    live = s.claude.stages["live"]
    parts = [f"# Replay: {name}", "",
             f"Live: {live.model}/{live.effort} | Report: {s.claude.stages['report'].model} | "
             f"Speed: {speed} | Lines: {len(segs)}", "",
             "## Timeline", *(rp.timeline or ["_No guidance produced._"]), "",
             "## Report",
             render_markdown(report) if report else "_Report unavailable (Claude call failed)._",
             "", "## Tokens", "```", format_report(summarize(usage_path)), "```", ""]
    out.write_text("\n".join(parts), encoding="utf-8")
    return out
