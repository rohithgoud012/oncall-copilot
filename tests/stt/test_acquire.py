import io
import tarfile
from pathlib import Path

import pytest

from oncall_copilot.stt.acquire import RELEASE_URL, acquire_sherpa_model, is_ready, model_files


FOUR = ("encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx", "tokens.txt")


def make_tar(path: Path, top: str, names=FOUR) -> None:
    with tarfile.open(path, "w:bz2") as tf:
        for n in names:
            info = tarfile.TarInfo(f"{top}/{n}")
            info.size = 1
            tf.addfile(info, io.BytesIO(b"x"))


class FakeDownload:
    def __init__(self, top="m1", names=FOUR):
        self.top, self.names, self.urls = top, names, []

    def __call__(self, url, target):
        self.urls.append(url)
        make_tar(Path(target), self.top, self.names)


def test_model_files_prefers_int8(tmp_path):
    for n in ("encoder.onnx", "encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx",
              "joiner.onnx", "tokens.txt"):
        (tmp_path / n).write_bytes(b"x")
    f = model_files(tmp_path)
    assert f["encoder"].name == "encoder.int8.onnx" and f["joiner"].name == "joiner.int8.onnx"
    assert f["decoder"].name == "decoder.onnx" and f["tokens"].name == "tokens.txt"
    assert is_ready(tmp_path)


def test_not_ready_when_missing(tmp_path):
    assert not is_ready(tmp_path)
    assert not is_ready(tmp_path / "nope")


def test_acquire_downloads_extracts_and_flattens(tmp_path):
    dl = FakeDownload()
    dest = acquire_sherpa_model("m1", tmp_path / "m1", download=dl)
    assert is_ready(dest) and not (dest / "m1").exists()
    assert dl.urls == [RELEASE_URL.format(name="m1")]
    assert [p.name for p in tmp_path.iterdir()] == ["m1"]  # temp files cleaned up


def test_acquire_skips_download_when_ready(tmp_path):
    for n in FOUR:
        (tmp_path / n).write_bytes(b"x")
    dl = FakeDownload()
    assert acquire_sherpa_model("m1", tmp_path, download=dl) == tmp_path
    assert dl.urls == []


def test_acquire_raises_runtimeerror_when_archive_incomplete(tmp_path):
    with pytest.raises(RuntimeError, match="incomplete"):
        acquire_sherpa_model("m1", tmp_path / "m1", download=FakeDownload(names=FOUR[:2]))
    assert not (tmp_path / "m1").exists()


def test_acquire_wraps_download_failure(tmp_path):
    def boom(url, target):
        raise OSError("offline")

    with pytest.raises(RuntimeError, match="offline"):
        acquire_sherpa_model("m1", tmp_path / "m1", download=boom)
