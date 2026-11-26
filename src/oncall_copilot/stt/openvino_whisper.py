"""Whisper via openvino_genai.WhisperPipeline (Intel GPU or CPU)."""
from __future__ import annotations

from pathlib import Path

import ctypes
import os
import sys

import numpy as np


def _preload_system_vc_runtime() -> None:
    """Load the system MSVC runtime before openvino_genai.

    Anaconda-based Pythons ship an old msvcp140.dll next to python.exe that wins
    the DLL search; openvino_genai (built with a newer MSVC) then crashes with an
    access violation inside std::mutex. Loading System32's copy first avoids it.
    """
    if sys.platform != "win32":
        return
    system32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    for name in ("vcruntime140", "vcruntime140_1", "msvcp140", "msvcp140_1"):
        try:
            ctypes.WinDLL(os.path.join(system32, name + ".dll"))
        except OSError:
            pass


def opt_out_of_telemetry() -> None:
    """Decline openvino_telemetry before OpenVINO is imported.

    openvino_telemetry has no env switch; its documented opt-out (`opt_in_out
    --opt_out`) writes "0" to %LOCALAPPDATA%/Intel Corporation/openvino_telemetry.
    We write the same consent file directly (via its own OptInChecker) so no
    opt-out event is sent over the network either.
    """
    try:
        from openvino_telemetry.utils.opt_in_checker import ConsentCheckResult, OptInChecker

        checker = OptInChecker()
        if checker.check(enable_opt_in_dialog=False) != ConsentCheckResult.DECLINED:
            checker.update_result(ConsentCheckResult.DECLINED)
    except Exception:
        pass


class OpenVinoWhisperTranscriber:
    def __init__(self, model_dir: Path, device: str):
        opt_out_of_telemetry()
        _preload_system_vc_runtime()
        import openvino_genai

        self.device = device
        self._pipe = openvino_genai.WhisperPipeline(str(model_dir), device)
        self._multilingual = self._pipe.get_generation_config().is_multilingual

    def transcribe(self, audio: np.ndarray, prompt_hint: str = "") -> str:
        kwargs: dict = {}
        if prompt_hint:
            kwargs["initial_prompt"] = prompt_hint
        if self._multilingual:
            kwargs.update(language="<|en|>", task="transcribe")
        result = self._pipe.generate(np.asarray(audio, dtype=np.float32).tolist(), **kwargs)
        texts = getattr(result, "texts", None)
        return (texts[0] if texts else str(result)).strip()
