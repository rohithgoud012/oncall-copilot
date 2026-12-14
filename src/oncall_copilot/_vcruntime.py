"""Load the system MSVC runtime before soxr and other native packages.

Anaconda-based Pythons ship an old msvcp140.dll next to python.exe that wins the
DLL search; native packages built with a newer MSVC then crash (access violation
inside std::mutex). Loading System32's copy first avoids it.
"""
from __future__ import annotations

import ctypes
import os
import sys


def preload_system_vc_runtime() -> None:
    if sys.platform != "win32":
        return
    system32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    for name in ("vcruntime140", "vcruntime140_1", "msvcp140", "msvcp140_1"):
        try:
            ctypes.WinDLL(os.path.join(system32, name + ".dll"))
        except OSError:
            pass
