"""Obtain a Whisper model in OpenVINO format.

Preferred: download a pre-converted model from the Hugging Face `OpenVINO`
organisation (no torch needed). Fallback: `optimum-cli export openvino`.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

_log = logging.getLogger(__name__)
PRECISIONS = ("int8", "fp16")  # preference order; repos are OpenVINO/<model>-<precision>-ov
_MARKER = "openvino_encoder_model.xml"


def is_ready(dest: Path) -> bool:
    return (Path(dest) / _MARKER).exists()


def acquire_whisper_model(model: str, dest: Path) -> Path:
    """Ensure an OpenVINO Whisper model (e.g. "whisper-small.en") exists in dest."""
    dest = Path(dest)
    if is_ready(dest):
        return dest
    errors: list[str] = []
    from huggingface_hub import snapshot_download

    for precision in PRECISIONS:
        repo = f"OpenVINO/{model}-{precision}-ov"
        try:
            snapshot_download(repo_id=repo, local_dir=str(dest))
        except Exception as e:
            errors.append(f"{repo}: {e!r}")
            _log.warning("download of %s failed: %r", repo, e)
            continue
        if is_ready(dest):
            _log.info("Whisper model downloaded from %s", repo)
            return dest
        errors.append(f"{repo}: incomplete download")
    cli = shutil.which("optimum-cli")
    if cli:
        dest.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [cli, "export", "openvino", "--model", f"openai/{model}", str(dest)],
            capture_output=True, text=True, encoding="utf-8")
        if proc.returncode == 0 and is_ready(dest):
            return dest
        errors.append(f"optimum-cli: {proc.stderr[-500:]}")
    else:
        errors.append("optimum-cli not installed")
    raise RuntimeError("could not obtain Whisper model: " + "; ".join(errors))
