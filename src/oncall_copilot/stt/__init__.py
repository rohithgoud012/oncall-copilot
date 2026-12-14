"""Speech-to-text: the ElevenLabs Scribe Realtime engine."""
from __future__ import annotations

from oncall_copilot.config import Settings
from oncall_copilot.stt.base import SpeechEngine, SpeechEvent, SpeechStream

__all__ = ["SpeechEngine", "SpeechEvent", "SpeechStream", "make_engine"]


def make_engine(s: Settings) -> SpeechEngine:
    from oncall_copilot.stt.scribe_realtime import ScribeEngine, api_key_from_env
    return ScribeEngine(
        api_key_from_env(), model=s.stt.scribe_model,
        endpoint_silence_s=s.stt.endpoint_silence_s, max_line_s=s.stt.max_line_s,
        keywords=s.stt.keywords, language=s.stt.language)
