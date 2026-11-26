"""Entry point: ``oncall-copilot [run|health]``."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Must run before soxr/onnxruntime load an older msvcp140.dll (crashes OpenVINO later).
from oncall_copilot.stt.openvino_whisper import _preload_system_vc_runtime

_preload_system_vc_runtime()

from oncall_copilot.config import Settings, load_settings  # noqa: E402

_log = logging.getLogger("oncall_copilot")


def _default_root() -> Path:
    here = Path(__file__).resolve().parents[2]  # repo root for an editable install
    return here if (here / "config" / "settings.yaml").exists() else Path.cwd()


def _setup_logging(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(data_dir / "oncall.log", encoding="utf-8"),
                  logging.StreamHandler(sys.stderr)])


def _make_cli(s: Settings):
    from oncall_copilot.brain.claude_cli import ClaudeCli
    from oncall_copilot.brain.usage import UsageLog

    return ClaudeCli(s.claude.cli, UsageLog(Path(s.paths.data_dir) / "usage.jsonl"))


def cmd_health(root: Path) -> int:
    from oncall_copilot.brain.health import Level, check_startup

    s = load_settings(root)
    st = check_startup(_make_cli(s), s)
    print(f"{st.level.value.upper()}: {st.message}")
    if st.fix:
        print(f"Fix: {st.fix}")
    return 0 if st.level is Level.GREEN else 1


def _vocab(root: Path) -> str:
    try:
        lines = (root / "config" / "vocabulary.txt").read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    return ", ".join(w.strip() for w in lines if w.strip() and not w.startswith("#"))


def cmd_run(root: Path) -> int:
    from oncall_copilot.app import App, register_hotkey
    from oncall_copilot.ui.bridge import Bridge, PanelApi

    s = load_settings(root)
    data_dir = Path(s.paths.data_dir)
    _setup_logging(data_dir)
    # OpenVINO's GPU compile can drop kernel.errors.txt into the cwd.
    os.chdir(data_dir)
    app = App(s, cli=_make_cli(s), vocab_hint=_vocab(root), root=root)
    api = PanelApi(app.start_call, app.end_call, app.model.toggle_drawer,
                   app.help_now, app.think_deeper, app.mark_asked, app.copy,
                   app.open_call_folder, app.generate_report, app.dismiss_post_call)
    register_hotkey(app.help_now)
    bridge = Bridge(app.model, api, width=s.ui.width, always_on_top=s.ui.always_on_top)
    _log.info("opening panel")
    try:
        bridge.run(on_started=app.startup, on_closed=app.shutdown)
    finally:
        _log.info("panel closed")
        app.shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="oncall-copilot")
    p.add_argument("command", nargs="?", default="run", choices=["run", "health"])
    p.add_argument("--root", type=Path, default=None, help="folder containing config/")
    args = p.parse_args(argv)
    root = (args.root or _default_root()).resolve()
    return cmd_health(root) if args.command == "health" else cmd_run(root)


if __name__ == "__main__":
    sys.exit(main())
