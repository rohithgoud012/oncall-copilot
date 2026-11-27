"""PyInstaller entry point.

Loads System32's MSVC runtime BEFORE anything else: an older msvcp140.dll
(Anaconda, or one collected into the bundle) would otherwise win the DLL search
and crash openvino_genai / onnxruntime.
"""
import ctypes
import os
import sys

if sys.platform == "win32":
    _sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    for _name in ("vcruntime140", "vcruntime140_1", "msvcp140", "msvcp140_1"):
        try:
            ctypes.WinDLL(os.path.join(_sys32, _name + ".dll"))
        except OSError:
            pass

from oncall_copilot.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
