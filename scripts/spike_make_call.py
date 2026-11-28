"""Throwaway: build a synthetic two-channel call (client.wav, engineer.wav, ground_truth.txt).

Usage: python scripts/spike_make_call.py <out-dir>
Windows SAPI TTS (via PowerShell) speaks each turn; turns alternate, with two 12 s silent
stretches, noise on both channels, keyboard clicks on the engineer channel and a 15% speaker
echo of the client in the engineer channel. Used only for the speech-model spike.
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

SR = 16000
PAUSE = "[pause]"
TURNS = [  # (speaker, text); silent 12 s stretch after turn 4 and turn 9
    ("client", "Hi. Our desktop sync client stopped syncing this morning and nothing is uploading."),
    ("engineer", "Thanks for calling. Sorry to hear that. Do you see any error message or icon on the ExampleProduct client?"),
    ("client", "There is a red icon, [pause] and it says sync policy. Error code 403."),
    ("engineer", "Okay, a 403 usually means the sign-in is out of date. Did anything change on your account recently?"),
    ("client", "Does that mean something about permissions? I changed my password yesterday."),
    ("engineer", "That's likely it. Can you sign out of the sync client and sign back in with the new password?"),
    ("client", "Okay, I signed out. [pause] Signing back in now. It still shows ERR_SYNC_TIMEOUT in the log."),
    ("engineer", "Got it. ERR_SYNC_TIMEOUT can follow a failed sign-in. Is the red icon in the system tray or inside the app window?"),
    ("client", "Yes, it's the tray icon, bottom right. ExampleProduct version 4.2."),
    ("engineer", "Thanks. I'll check the sync policy on ExampleService from my side while you send me a screenshot."),
    ("client", "Okay, thanks. I'll send you a screenshot."),
    ("engineer", "Perfect. I'll follow up by email today. Have a good day."),
]
SILENT_AFTER = {4, 9}  # 1-based turn numbers
VOICES = {"client": "Microsoft Zira Desktop", "engineer": "Microsoft David Desktop"}


def synth(parts: list[tuple[str, str, Path]]) -> None:
    """parts: (voice, text, out path). One PowerShell run for all of them."""
    spec = [{"voice": v, "text": t, "path": str(p)} for v, t, p in parts]
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "$spec = Get-Content -Raw -Encoding UTF8 $env:SPEC_JSON | ConvertFrom-Json;"
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,"
        "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono);"
        "foreach($s in $spec){$sy = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        "$sy.SelectVoice($s.voice);$sy.SetOutputToWaveFile($s.path,$fmt);$sy.Speak($s.text);$sy.Dispose()}"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(spec, f)
    env = {**__import__("os").environ, "SPEC_JSON": f.name}
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, env=env)


def read_wav(p: Path) -> np.ndarray:
    with wave.open(str(p)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def write_wav(p: Path, x: np.ndarray) -> None:
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def dbfs_noise(rng, n: int, dbfs: float) -> np.ndarray:
    return rng.standard_normal(n).astype(np.float32) * (10 ** (dbfs / 20))


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    random.seed(7)
    tmp = Path(tempfile.mkdtemp(prefix="spike_tts_"))
    parts, plan = [], []
    for i, (spk, text) in enumerate(TURNS, 1):
        chunks = [c.strip() for c in text.split(PAUSE)]
        paths = []
        for k, c in enumerate(chunks):
            p = tmp / f"t{i}_{k}.wav"
            parts.append((VOICES[spk], c, p))
            paths.append(p)
        plan.append((i, spk, text.replace(" " + PAUSE, "").replace(PAUSE, ""), paths))
    synth(parts)

    sides = {"client": [], "engineer": []}  # (start_sample, audio)
    truth, silences = [], []
    pos = int(0.5 * SR)
    for i, spk, text, paths in plan:
        start = pos
        for k, p in enumerate(paths):
            a = read_wav(p)
            if k:
                pos += int(0.7 * SR)  # mid-sentence pause
            sides[spk].append((pos, a))
            pos += len(a)
        truth.append((spk, start / SR, pos / SR, text))
        gap = 12.0 if i in SILENT_AFTER else random.uniform(0.6, 1.2)
        if i in SILENT_AFTER:
            silences.append((pos / SR, pos / SR + gap))
        pos += int(gap * SR)
    total = pos + int(1.0 * SR)

    chan = {}
    for spk, items in sides.items():
        x = np.zeros(total, dtype=np.float32)
        for s, a in items:
            x[s:s + len(a)] += a
        chan[spk] = x
    client = chan["client"] + dbfs_noise(rng, total, -45)
    eng = chan["engineer"] + dbfs_noise(rng, total, -50) + 0.15 * chan["client"]
    for _ in range(int(total / SR * 1.5)):  # sparse keyboard-like clicks
        s = int(rng.integers(0, total - 400))
        burst = rng.standard_normal(300).astype(np.float32) * np.exp(-np.arange(300) / 40) * 0.05
        eng[s:s + 300] += burst
    write_wav(out / "client.wav", client)
    write_wav(out / "engineer.wav", eng)
    lines = [f"# total {total / SR:.2f}"]
    lines += [f"SILENCE\t{a:.2f}\t{b:.2f}" for a, b in silences]
    lines += [f"{s}\t{a:.2f}\t{b:.2f}\t{t}" for s, a, b, t in truth]
    (out / "ground_truth.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({total / SR:.1f} s), silences {silences}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
