"""Manual check: print per-speaker RMS levels for a few seconds.

Usage: python scripts/smoke_audio.py [seconds]   (default 10)
Play audio (client/loopback) and speak into the mic (engineer).
"""
import sys
import threading
import time

import numpy as np

from oncall_copilot.audio.capture import WasapiCapture


def pump(src, label, stop, stats):
    try:
        for f in src.frames():
            stats[label].append(float(np.sqrt(np.mean(f.pcm ** 2))))
            if stop.is_set():
                break
    except Exception as e:  # report instead of dying silently
        print(f"[{label}] error: {e!r}")


def main() -> None:
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    srcs = {
        "client": WasapiCapture("client", "loopback", None,
                                on_device_change=lambda: print("client: device changed")),
        "engineer": WasapiCapture("engineer", "mic", None,
                                  on_device_change=lambda: print("engineer: device changed")),
    }
    stop = threading.Event()
    stats = {k: [] for k in srcs}
    threads = [threading.Thread(target=pump, args=(s, k, stop, stats), daemon=True)
               for k, s in srcs.items()]
    for t in threads:
        t.start()
    end = time.monotonic() + secs
    while time.monotonic() < end:
        time.sleep(1.0)
        print("  ".join(
            f"{k}: frames={len(v)} rms={(np.mean(v[-33:]) if v else 0):.4f}"
            for k, v in stats.items()))
    stop.set()
    for s in srcs.values():
        s.close()


if __name__ == "__main__":
    main()
