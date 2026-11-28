"""Obtain speech models: sherpa-onnx streaming archives, and (legacy) OpenVINO Whisper.

Whisper, OpenVINO format:

Preferred: download a pre-converted model from the Hugging Face `OpenVINO`
organisation (no torch needed). Fallback: `optimum-cli export openvino`.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable

_log = logging.getLogger(__name__)
PRECISIONS = ("int8", "fp16")  # preference order; repos are OpenVINO/<model>-<precision>-ov
REQUIRED_FILES = (
    "openvino_encoder_model.xml", "openvino_encoder_model.bin",
    "openvino_decoder_model.xml", "openvino_decoder_model.bin",
    "openvino_tokenizer.xml", "openvino_tokenizer.bin",
    "openvino_detokenizer.xml", "openvino_detokenizer.bin",
    "config.json", "generation_config.json", "preprocessor_config.json",
)


def whisper_is_ready(dest: Path) -> bool:
    return all((Path(dest) / f).is_file() for f in REQUIRED_FILES)


def acquire_whisper_model(model: str, dest: Path) -> Path:
    """Ensure an OpenVINO Whisper model (e.g. "whisper-small.en") exists in dest."""
    dest = Path(dest)
    if whisper_is_ready(dest):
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
        if whisper_is_ready(dest):
            _log.info("Whisper model downloaded from %s", repo)
            return dest
        errors.append(f"{repo}: incomplete download")
    cli = shutil.which("optimum-cli")
    if cli:
        dest.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [cli, "export", "openvino", "--model", f"openai/{model}", str(dest)],
            capture_output=True, text=True, encoding="utf-8")
        if proc.returncode == 0 and whisper_is_ready(dest):
            return dest
        errors.append(f"optimum-cli: {proc.stderr[-500:]}")
    else:
        errors.append("optimum-cli not installed")
    raise RuntimeError("could not obtain Whisper model: " + "; ".join(errors))


RELEASE_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{name}.tar.bz2"


def model_files(dest: Path) -> dict[str, Path]:
    """Encoder/decoder/joiner/tokens inside a sherpa model dir, preferring int8 files."""
    dest = Path(dest)
    out: dict[str, Path] = {}
    for part in ("encoder", "decoder", "joiner"):
        found = sorted(dest.glob(f"{part}*.int8.onnx")) or sorted(dest.glob(f"{part}*.onnx"))
        if not found:
            raise FileNotFoundError(f"no {part} model in {dest}")
        out[part] = found[0]
    tokens = dest / "tokens.txt"
    if not tokens.is_file():
        raise FileNotFoundError(f"no tokens.txt in {dest}")
    out["tokens"] = tokens
    return out


def is_ready(dest: Path) -> bool:
    try:
        model_files(dest)
    except OSError:
        return False
    return True


def _download(url: str, target: Path) -> None:
    with urllib.request.urlopen(url, timeout=60) as r, open(target, "wb") as f:
        shutil.copyfileobj(r, f)


def acquire_sherpa_model(name: str, dest: Path,
                         download: Callable[[str, Path], None] = _download) -> Path:
    """Download and extract the sherpa-onnx model archive `name` so its files sit directly in dest."""
    dest = Path(dest)
    if is_ready(dest):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = RELEASE_URL.format(name=name)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        tmp_dir = Path(tmp)
        archive = tmp_dir / "model.tar.bz2"
        extracted = tmp_dir / "x"
        try:
            download(url, archive)
            with tarfile.open(archive, "r:bz2") as tf:
                tf.extractall(extracted, filter="data")
        except Exception as e:
            raise RuntimeError(f"could not obtain speech model {name}: {e!r}") from e
        entries = list(extracted.iterdir())
        root = entries[0] if len(entries) == 1 and entries[0].is_dir() else extracted
        if not is_ready(root):
            raise RuntimeError(f"could not obtain speech model {name}: archive is incomplete")
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(root), str(dest))
    _log.info("speech model %s ready in %s", name, dest)
    return dest
