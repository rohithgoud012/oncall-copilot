"""Settings loading and validation."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.dataclasses import dataclass

from oncall_copilot.brain.gates import DEFAULT_BACKCHANNEL


def resource_root() -> Path:
    """Folder holding config/, prompts/, playbooks/, knowledge/ and samples/.

    From source: the repo root (falls back to the cwd). Frozen: a copy beside the
    exe if the user put one there (so tuning files are editable), else the bundle.
    """
    if getattr(sys, "frozen", False):
        beside = Path(sys.executable).resolve().parent
        if (beside / "config" / "settings.yaml").exists():
            return beside
        return Path(getattr(sys, "_MEIPASS", beside))
    here = Path(__file__).resolve().parents[2]
    return here if (here / "config" / "settings.yaml").exists() else Path.cwd()


def _default_data_dir() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path.home() / "Downloads" / "oncall-transcribes"


@dataclass(config=ConfigDict(extra="forbid"))
class StageCfg:
    model: str
    effort: str
    timeout_s: float

    @field_validator("model")
    @classmethod
    def _allowed_model(cls, v: str) -> str:
        low = v.lower()
        if "opus" in low or not ("haiku" in low or "sonnet" in low):
            raise ValueError(f"model {v!r} not allowed: only haiku or sonnet")
        return v


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AudioCfg(_Strict):
    loopback_device: str | None = None
    mic_device: str | None = None
    sample_rate: int = 16000
    keep_audio: bool = False


class SttCfg(_Strict):
    # ElevenLabs Scribe Realtime; the API key comes from ELEVENLABS_API_KEY (or local_secrets.py)
    endpoint_silence_s: float = 1.0
    max_line_s: float = 20.0
    scribe_model: str = "scribe_v2_realtime"
    keywords: list[str] = Field(default_factory=list)  # names/codes to bias towards, e.g. venues
    language: str = "en"  # "" lets Scribe detect it


class ClaudeCfg(_Strict):
    cli: list[str] = Field(default_factory=lambda: ["claude"])
    stages: dict[str, StageCfg]

    @field_validator("stages")
    @classmethod
    def _required_stages(cls, v: dict[str, StageCfg]) -> dict[str, StageCfg]:
        missing = {"live", "deep", "report", "ping"} - v.keys()
        if missing:
            raise ValueError(f"missing stages: {sorted(missing)}")
        return v


class GatesCfg(_Strict):
    min_words: int = 4
    min_gap_s: float = 6
    quiet_s: float = 1.0
    rotation_turns: int = 25
    deep_cooldown_s: float = 60
    auto_answer: bool = False
    backchannels: list[str] = Field(default_factory=lambda: list(DEFAULT_BACKCHANNEL))


class TimersCfg(_Strict):
    idle_auth_check_s: float = 600
    offline_recheck_s: float = 30
    end_call_suggest_s: float = 45


class UiCfg(_Strict):
    width: int = 900
    always_on_top: bool = True
    hotkey: str = "ctrl+shift+space"


class PathsCfg(_Strict):
    data_dir: Path = Field(default_factory=_default_data_dir)

    @field_validator("data_dir", mode="before")
    @classmethod
    def _none_is_default(cls, v):
        return _default_data_dir() if v is None else v


class Settings(_Strict):
    audio: AudioCfg = Field(default_factory=AudioCfg)
    stt: SttCfg = Field(default_factory=SttCfg)
    claude: ClaudeCfg
    gates: GatesCfg = Field(default_factory=GatesCfg)
    timers: TimersCfg = Field(default_factory=TimersCfg)
    ui: UiCfg = Field(default_factory=UiCfg)
    paths: PathsCfg = Field(default_factory=PathsCfg)


def load_settings(root: Path) -> Settings:
    """Load ``<root>/config/settings.yaml``."""
    text = (Path(root) / "config" / "settings.yaml").read_text(encoding="utf-8")
    return Settings.model_validate(yaml.safe_load(text) or {})
