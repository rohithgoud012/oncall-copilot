"""Obtain the sherpa-onnx streaming speech model from the sherpa-onnx GitHub releases."""
from __future__ import annotations

import logging
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable

_log = logging.getLogger(__name__)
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
