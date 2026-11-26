import subprocess
from pathlib import Path

import huggingface_hub
import pytest

from oncall_copilot.stt import acquire
from oncall_copilot.stt.acquire import REQUIRED_FILES, acquire_whisper_model, is_ready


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
    assert is_ready(dest)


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
    assert not is_ready(dest)
    acquire_whisper_model("whisper-small.en", dest)
    assert hub.calls and is_ready(dest)
