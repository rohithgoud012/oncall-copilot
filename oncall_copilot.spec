# PyInstaller one-folder build: `pyinstaller oncall_copilot.spec`
# -> dist/oncall-copilot/oncall-copilot.exe. Models are NOT bundled (fetched on first run).
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files

root = Path(SPECPATH)
datas, binaries, hiddenimports = [], [], []
for pkg in ("openvino", "openvino_genai", "openvino_tokenizers", "openvino_telemetry",
            "faster_whisper", "webview", "onnxruntime", "soxr", "pyaudiowpatch"):
    try:
        d, b, h = collect_all(pkg)
    except Exception:
        continue
    datas += d
    binaries += b
    hiddenimports += h
datas += collect_data_files("oncall_copilot")  # silero_vad.onnx, LICENSE, ui/web
datas += [(str(root / name), name) for name in
          ("config", "prompts", "playbooks", "samples", "knowledge")
          if (root / name).is_dir()]
hiddenimports += ["PyAudioWPatch", "keyboard", "pypdf", "rank_bm25", "yaml"]

a = Analysis([str(root / "packaging" / "entry.py")], pathex=[str(root / "src")],
             binaries=binaries, datas=datas, hiddenimports=hiddenimports,
             excludes=["torch", "tensorboard", "matplotlib", "tkinter"])

# The system MSVC runtime must come from System32 (entry.py preloads it); a stale
# copy bundled next to the exe would shadow it and crash OpenVINO.
_VC = {"msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"}
a.binaries = [b for b in a.binaries if Path(b[0]).name.lower() not in _VC]

pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="oncall-copilot", console=True)
coll = COLLECT(exe, a.binaries, a.datas, name="oncall-copilot")
