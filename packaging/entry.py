"""PyInstaller entry point.

Loads System32's MSVC runtime BEFORE anything else (see oncall_copilot._vcruntime):
an older msvcp140.dll (Anaconda, or one collected into the bundle) would otherwise
win the DLL search and crash onnxruntime / sherpa-onnx.
"""
import sys

from oncall_copilot._vcruntime import preload_system_vc_runtime

preload_system_vc_runtime()

from oncall_copilot.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
