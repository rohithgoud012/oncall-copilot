import io
import subprocess
import tarfile
from pathlib import Path

import huggingface_hub
import pytest

from oncall_copilot.stt import acquire
from oncall_copilot.stt.acquire import (
    RELEASE_URL, REQUIRED_FILES, acquire_sherpa_model, acquire_whisper_model, is_ready, model_files,
    whisper_is_ready)


def populate(dest: Path, skip=()):
    dest.mkdir(parents=True, exist_ok=True)
    for f in REQUIRED_FILES:
        if f not in skip:
            (dest / f).write_text("x")


class Hub:
    """Fake snapshot_download: fails for the listed precisions, else writes the model."""

    def __init__(self, fail=()):
        self.fail, self.calls = fail, []

    def __call__(self, repo_id, local_dir):
        self.calls.append(repo_id)
        if any(p in repo_id for p in self.fail):
            raise OSError("404")
        populate(Path(local_dir))


def test_int8_succeeds(tmp_path, monkeypatch):
    hub = Hub()
    monkeypatch.setattr(huggingface_hub, "snapshot_download", hub)
    dest = tmp_path / "m"
    assert acquire_whisper_model("whisper-small.en", dest) == dest
    assert hub.calls == ["OpenVINO/whisper-small.en-int8-ov"]
    assert whisper_is_ready(dest)


def test_int8_fails_then_fp16(tmp_path, monkeypatch):
    hub = Hub(fail=("int8",))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", hub)
    acquire_whisper_model("whisper-small.en", tmp_path / "m")
    assert hub.calls == ["OpenVINO/whisper-small.en-int8-ov", "OpenVINO/whisper-small.en-fp16-ov"]


def test_both_fail_uses_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(huggingface_hub, "snapshot_download", Hub(fail=("int8", "fp16")))
    monkeypatch.setattr(acquire.shutil, "which", lambda n: "optimum-cli.exe")
    ran = []

    def fake_run(cmd, **kw):
        ran.append(cmd)
        populate(tmp_path / "m")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(acquire.subprocess, "run", fake_run)
    acquire_whisper_model("whisper-small.en", tmp_path / "m")
    assert ran == [["optimum-cli.exe", "export", "openvino", "--model",
                    "openai/whisper-small.en", str(tmp_path / "m")]]


def test_both_fail_no_cli_raises_with_all_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(huggingface_hub, "snapshot_download", Hub(fail=("int8", "fp16")))
    monkeypatch.setattr(acquire.shutil, "which", lambda n: None)
    with pytest.raises(RuntimeError) as e:
        acquire_whisper_model("whisper-small.en", tmp_path / "m")
    msg = str(e.value)
    assert "int8" in msg and "fp16" in msg and "optimum-cli not installed" in msg


def test_already_complete_downloads_nothing(tmp_path, monkeypatch):
    hub = Hub()
    monkeypatch.setattr(huggingface_hub, "snapshot_download", hub)
    populate(tmp_path / "m")
    acquire_whisper_model("whisper-small.en", tmp_path / "m")
    assert hub.calls == []


def test_partial_dir_is_repaired(tmp_path, monkeypatch):
    hub = Hub()
    monkeypatch.setattr(huggingface_hub, "snapshot_download", hub)
    dest = tmp_path / "m"
    populate(dest, skip=("openvino_decoder_model.bin",))  # encoder present, decoder bin missing
    assert not whisper_is_ready(dest)
    acquire_whisper_model("whisper-small.en", dest)
    assert hub.calls and whisper_is_ready(dest)


# --- sherpa archives ---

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
