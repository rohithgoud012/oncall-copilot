"""Fetch the OpenVINO Whisper model into <data_dir>/models/<model>-ov.

Usage: python scripts/export_whisper.py [--model whisper-small.en] [--dest DIR]
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from oncall_copilot.config import load_settings
from oncall_copilot.stt import LEGACY_WHISPER_MODEL, whisper_model_dir
from oncall_copilot.stt.acquire import acquire_whisper_model


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=LEGACY_WHISPER_MODEL)
    ap.add_argument("--dest", type=Path, help="default: <data_dir>/models/<model>-ov")
    args = ap.parse_args()
    s = load_settings(Path(__file__).resolve().parents[1])
    print(acquire_whisper_model(args.model, args.dest or whisper_model_dir(s)))


if __name__ == "__main__":
    main()
