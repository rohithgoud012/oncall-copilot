"""Throwaway spike: streaming speech models (sherpa-onnx) vs today's Whisper on a two-channel call.

Usage: python scripts/spike_stt.py <call-dir> <model-dir>...   (markdown to stdout)
<call-dir> holds client.wav and engineer.wav (16 kHz mono 16-bit) and optionally ground_truth.txt
(see spike_make_call.py). Without it, silent stretches of >= 10 s on both channels are detected.
"""
from __future__ import annotations

import re
import statistics
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np


from oncall_copilot.config import load_settings, load_vocabulary, resource_root
from oncall_copilot.stt import make_transcriber

SR = 16000
CHUNK = int(0.1 * SR)
CHANNELS = ("client", "engineer")


def read_wav(p: Path) -> np.ndarray:
    with wave.open(str(p)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, p
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def load_truth(call: Path, audio: dict[str, np.ndarray]):
    """-> (reference lines [(speaker, start, end, text)], silent stretches [(a, b)])."""
    refs, sil = [], []
    gt = call / "ground_truth.txt"
    if gt.exists():
        for line in gt.read_text(encoding="utf-8").splitlines():
            f = line.split("\t")
            if line.startswith("SILENCE"):
                sil.append((float(f[1]), float(f[2])))
            elif len(f) == 4 and not line.startswith("#"):
                refs.append((f[0], float(f[1]), float(f[2]), f[3]))
        return refs, sil
    n = min(len(a) for a in audio.values()) // CHUNK
    quiet = np.ones(n, bool)
    for a in audio.values():
        rms = np.sqrt((a[:n * CHUNK].reshape(n, CHUNK) ** 2).mean(1))
        quiet &= 20 * np.log10(rms + 1e-9) < -38
    i = 0
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            if (j - i) * 0.1 >= 10:
                sil.append((i * 0.1, j * 0.1))
            i = j
        else:
            i += 1
    return refs, sil


def in_any(t: float, sil) -> bool:
    return any(a <= t <= b for a, b in sil)


def make_recognizer(model: Path):
    import sherpa_onnx  # imported late: loading it before OpenVINO Whisper crashes Whisper's load (access violation)
    def pick(prefix):
        c = sorted(model.glob(f"{prefix}*.int8.onnx")) or sorted(model.glob(f"{prefix}*.onnx"))
        return str(c[0])
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(model / "tokens.txt"), encoder=pick("encoder"), decoder=pick("decoder"),
        joiner=pick("joiner"), num_threads=2, sample_rate=SR, decoding_method="greedy_search",
        enable_endpoint_detection=True, rule2_min_trailing_silence=1.0)


def run_channel(rec, audio: np.ndarray, vad_thr: float, paced: bool, t0: float, out: dict) -> None:
    """Feed one channel in 100 ms chunks; fill out['finals'] (endpoint t, text, first-partial t), 'first', 'end', 'wall'."""
    try:
        from oncall_copilot.audio.vad import SileroDetector
        s = rec.create_stream()
        vad = SileroDetector(vad_thr)
        finals, first_delays, end_delays = [], [], []
        line_start = None        # audio time where Silero first saw speech in this line
        first_partial_t = None   # audio time of this line's first non-empty partial
        for i in range(0, len(audio), CHUNK):
            chunk = audio[i:i + CHUNK]
            t_end = (i + len(chunk)) / SR
            if paced:
                wait = t0 + t_end - time.perf_counter()  # chunk is "heard" once fully captured
                if wait > 0:
                    time.sleep(wait)
            if vad.is_speech(chunk) and line_start is None:
                line_start = i / SR
            s.accept_waveform(SR, chunk)
            while rec.is_ready(s):
                rec.decode_stream(s)
            text = rec.get_result(s)
            now = time.perf_counter()
            if text and first_partial_t is None:
                first_partial_t = t_end
                if line_start is not None:
                    first_delays.append((now - t0) - line_start)
            if rec.is_endpoint(s):
                if text:
                    finals.append((t_end, text, first_partial_t))
                    end_delays.append(now - (t0 + t_end))
                rec.reset(s)
                line_start = first_partial_t = None
        s.accept_waveform(SR, np.zeros(int(0.8 * SR), np.float32))
        s.input_finished()
        while rec.is_ready(s):
            rec.decode_stream(s)
        text = rec.get_result(s)
        if text:
            end_t = len(audio) / SR
            finals.append((end_t, text, first_partial_t if first_partial_t is not None else end_t))
        out.update(finals=finals, first=first_delays, end=end_delays, wall=time.perf_counter() - t0)
    except Exception as e:  # reported, not raised, so a sharing failure shows in the table
        out["error"] = f"{type(e).__name__}: {e}"


def run_model(model: Path, audio, vad_thr, sil):
    # Shared recogniser, paced real-time, two threads.
    rec = make_recognizer(model)
    outs = {c: {} for c in CHANNELS}
    cpu0, t0 = time.process_time(), time.perf_counter()
    th = [threading.Thread(target=run_channel, args=(rec, audio[c], vad_thr, True, t0, outs[c])) for c in CHANNELS]
    [t.start() for t in th]
    [t.join() for t in th]
    wall, cpu = time.perf_counter() - t0, time.process_time() - cpu0
    length = max(len(a) for a in audio.values()) / SR
    # Control: one recogniser per stream, unpaced, sequential.
    ctrl = {}
    for c in CHANNELS:
        o = {}
        run_channel(make_recognizer(model), audio[c], vad_thr, False, time.perf_counter(), o)
        ctrl[c] = o
    same = all([f[1] for f in outs[c].get("finals", [])] == [f[1] for f in ctrl[c].get("finals", [])]
               for c in CHANNELS)
    errs = [outs[c]["error"] for c in CHANNELS if "error" in outs[c]]
    first = [d for c in CHANNELS for d in outs[c].get("first", [])]
    end = [d for c in CHANNELS for d in outs[c].get("end", [])]
    invented = [(c, f) for c in CHANNELS for f in outs[c].get("finals", []) if in_any(f[2], sil)]
    return dict(name=model.name, finals={c: outs[c].get("finals", []) for c in CHANNELS}, first=first, end=end,
                cpu=cpu / wall, wall=wall, length=length, keeps_up=wall <= length + 5 and not errs,
                invented=invented, same=same, errs=errs)


def med(xs):
    return f"{statistics.median(xs):.2f}" if xs else "-"


def mx(xs):
    return f"{max(xs):.2f}" if xs else "-"


def words(t):
    return re.findall(r"[a-z0-9_']+", t.lower().replace("-", " "))


def wer(ref: list[str], hyp: list[str]) -> float:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[len(hyp)] / max(1, len(ref))


def mmss(t):
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"


def whisper_baseline(call: Path, s, vocab: str):
    """Today's Whisper through replay.transcribe_wavs. The Whisper pipeline must be built BEFORE
    anything imports onnxruntime/Silero (the reverse order crashes OpenVINO with an access
    violation in this venv), so build it first and hand it to transcribe_wavs."""
    tr = make_transcriber(s)
    from oncall_copilot.replay import cli
    cli.make_transcriber = lambda _s: tr
    return cli.transcribe_wavs(call / "client.wav", call / "engineer.wav", s, vocab)


def main(call: Path, models: list[Path]) -> None:
    audio = {c: read_wav(call / f"{c}.wav") for c in CHANNELS}
    refs, sil = load_truth(call, audio)
    root = resource_root()
    s = load_settings(root)
    length = max(len(a) for a in audio.values()) / SR

    t0 = time.perf_counter()
    wsegs = whisper_baseline(call, s, load_vocabulary(root))
    w_wall = time.perf_counter() - t0
    wfinals = {c: [(g.end, g.text, g.start) for g in wsegs if g.speaker == c] for c in CHANNELS}
    w_inv = [(c, f) for c in CHANNELS for f in wfinals[c] if in_any(f[2], sil) or in_any((f[2] + f[0]) / 2, sil)]
    results = [run_model(m, audio, s.vad.threshold, sil) for m in models]

    def wers(finals):
        out = []
        for c in CHANNELS:
            ref = [w for r in refs if r[0] == c for w in words(r[3])]
            out.append(f"{wer(ref, [w for f in finals[c] for w in words(f[1])]) * 100:.0f}%" if ref else "-")
        return " / ".join(out)

    print(f"# Speech model spike: {call.name}\n")
    print(f"Audio {length:.1f} s, silent stretches: {', '.join(f'{a:.0f}-{b:.0f} s' for a, b in sil) or 'none'}. "
          "Delays in seconds (median / max). CPU = cores busy on average. WER = client / engineer vs reference.\n")
    print("| Model | First-word delay | Line-end delay | CPU | Keeps up (wall vs audio+5 s) | Invented lines | "
          "WER c/e | Shared recogniser == one per stream | Finals |")
    print("|---|---|---|---|---|---|---|---|---|")
    print(f"| Whisper (today, offline) | - | - | - | wall {w_wall:.0f} s (offline) | {len(w_inv)} | "
          f"{wers(wfinals) if refs else 'n/a'} | - | {len(wsegs)} |")
    for r in results:
        sharing = ("yes" if r["same"] else "NO") + (f"; errors: {r['errs']}" if r["errs"] else "")
        print(f"| {r['name']} | {med(r['first'])} / {mx(r['first'])} | {med(r['end'])} / {mx(r['end'])} | "
              f"{r['cpu']:.2f} | {'yes' if r['keeps_up'] else 'NO'} ({r['wall']:.0f} s vs {r['length']:.0f} s) | "
              f"{len(r['invented'])} | {wers(r['finals']) if refs else 'n/a'} | {sharing} | "
              f"{sum(len(v) for v in r['finals'].values())} |")
    for name, inv in [("Whisper", w_inv)] + [(r["name"], r["invented"]) for r in results]:
        for c, f in inv:
            print(f"\nInvented ({name}, {c} @ {mmss(f[2])}): {f[1]!r}")

    print("\n## Transcripts\n")
    cols = (["Reference"] if refs else []) + ["Whisper"] + [r["name"] for r in results]
    for c in CHANNELS:
        print(f"### {c}\n")
        print("| " + " | ".join(cols) + " |")
        print("|" + "---|" * len(cols))
        cells = []
        if refs:
            cells.append("<br>".join(f"[{mmss(a)}] {t}" for sp, a, b, t in refs if sp == c))
        cells.append("<br>".join(f"[{mmss(f[2])}] {f[1]}" for f in wfinals[c]))
        cells += ["<br>".join(f"[{mmss(f[2])}] {f[1]}" for f in r["finals"][c]) for r in results]
        print("| " + " | ".join(x.replace("|", "/") or "(none)" for x in cells) + " |\n")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]])
