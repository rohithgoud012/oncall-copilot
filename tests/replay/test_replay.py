import json
import re
import sys
from pathlib import Path

import pytest

from oncall_copilot.config import load_settings
from oncall_copilot.replay.cli import run_replay
from oncall_copilot.session.models import Segment

ROOT = Path(__file__).resolve().parents[2]
FAKE = ROOT / "tests" / "fakes" / "fake_claude.py"
# One payload that is valid as a live reply AND as an end-of-call report.
PAYLOAD = json.dumps({
    "chg": 1, "say": "Could you share the exact error text?",
    "next": {"kind": "ask", "text": "Get the exact error", "src": "general"},
    "summary": "Client could not sync.", "call_type": "troubleshooting",
    "issue_in_client_words": "It will not sync.", "status": "in_progress",
    "root_cause": {"status": "unknown", "text": "Not found yet"},
    "client_email": "Hi, thanks for your time.", "ticket_note": "Investigating sync.",
})
SCRIPT = [
    {"t": 0.0, "speaker": "client", "text": "Hi, my sync has been failing since this morning and I cannot see my files."},
    {"t": 6.0, "speaker": "engineer", "text": "Sorry to hear that, let me look into it with you."},
    {"t": 10.0, "speaker": "client", "text": "ok"},
    {"t": 12.0, "speaker": "client", "text": "yeah"},
    {"t": 20.0, "speaker": "client", "text": "It says the folder is locked by another process, does that help you?"},
]


@pytest.fixture
def settings(monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "json:" + PAYLOAD)
    monkeypatch.setenv("FAKE_CLAUDE_ARGV_LOG", str(tmp_path / "argv.jsonl"))
    s = load_settings(ROOT)
    s.claude.cli = [sys.executable, str(FAKE)]
    return s


def _script(tmp_path):
    p = tmp_path / "call.json"
    p.write_text(json.dumps(SCRIPT), encoding="utf-8")
    return p


def _argv_models(tmp_path):
    rows = [json.loads(l) for l in (tmp_path / "argv.jsonl").read_text(encoding="utf-8").splitlines()]
    return [r["argv"][r["argv"].index("--model") + 1] for r in rows if "-p" in r["argv"]]


def test_script_replay_timeline(settings, tmp_path):
    out = run_replay(_script(tmp_path), settings, "fast", None, tmp_path / "out", root=ROOT)
    assert re.fullmatch(r"replay-call-\d{8}-\d{6}\.md", out.name)
    text = out.read_text(encoding="utf-8")
    entries = re.findall(r"^\[\d\d:\d\d\] SAY: .+ / NEXT: .+$", text, re.M)
    assert 1 <= len(entries) <= 3


def test_replay_includes_report_and_token_summary(settings, tmp_path):
    text = run_replay(_script(tmp_path), settings, "fast", None, tmp_path / "out",
                      root=ROOT).read_text(encoding="utf-8")
    assert "## Report" in text and "Client could not sync." in text
    tokens = text.split("## Tokens", 1)[1]
    assert re.search(r"^live\s", tokens, re.M) and re.search(r"^report\s", tokens, re.M)


def test_live_model_override_used(settings, tmp_path):
    run_replay(_script(tmp_path), settings, "fast", "sonnet", tmp_path / "out", root=ROOT)
    models = _argv_models(tmp_path)
    assert models.count("sonnet") >= 2 and "haiku" not in models  # live turns + report


def test_default_live_model_is_haiku(settings, tmp_path):
    run_replay(_script(tmp_path), settings, "fast", None, tmp_path / "out", root=ROOT)
    assert "haiku" in _argv_models(tmp_path)


def test_opus_override_rejected(settings, tmp_path):
    with pytest.raises(ValueError, match="opus"):
        run_replay(_script(tmp_path), settings, "fast", "opus", tmp_path / "out", root=ROOT)
    assert not (tmp_path / "argv.jsonl").exists()  # nothing was sent to Claude


def test_opus_override_exits_non_zero(settings, tmp_path, capsys):
    from oncall_copilot.__main__ import main
    code = main(["replay", str(_script(tmp_path)), "--live-model", "opus", "--root", str(ROOT),
                 "--out-dir", str(tmp_path / "out")])
    assert code != 0
    assert "opus" in capsys.readouterr().err


def test_call_dir_replay_reads_transcript_jsonl(settings, tmp_path):
    d = tmp_path / "20260101-120000-abcd"
    d.mkdir()
    lines = [Segment("client" if x["speaker"] == "client" else "engineer", x["t"], x["t"] + 4, x["text"])
             for x in SCRIPT]
    (d / "transcript.jsonl").write_text(
        "\n".join(json.dumps(sg.__dict__) for sg in lines) + "\n", encoding="utf-8")
    out = run_replay(d, settings, "fast", None, tmp_path / "out", root=ROOT)
    text = out.read_text(encoding="utf-8")
    assert out.name.startswith("replay-20260101-120000-abcd-")
    assert "SAY:" in text and "## Report" in text


def test_samples_are_valid_scripts():
    for name in ("status_check", "troubleshooting", "escalation"):
        rows = json.loads((ROOT / "samples" / f"{name}.json").read_text(encoding="utf-8"))
        assert 15 <= len(rows) <= 30
        assert all(r["speaker"] in ("client", "engineer") and isinstance(r["t"], (int, float))
                   and r["text"] for r in rows)
        assert [r["t"] for r in rows] == sorted(r["t"] for r in rows)


def test_malformed_script_row_exits_2_with_message(settings, tmp_path, capsys):
    from oncall_copilot.__main__ import main
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"t": 0, "speaker": "client"}]), encoding="utf-8")
    code = main(["replay", str(bad), "--root", str(ROOT), "--out-dir", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("error:") and "line 1" in err and "Traceback" not in err


def test_kb_error_does_not_kill_replay(settings, tmp_path, monkeypatch):
    from oncall_copilot.kb.local_bm25 import LocalBM25Source

    calls = {"n": 0}
    real = LocalBM25Source.search

    def flaky(self, q, k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("kb down")
        return real(self, q, k)

    monkeypatch.setattr(LocalBM25Source, "search", flaky)
    from oncall_copilot.replay.cli import _Replayer
    from oncall_copilot.brain.claude_cli import ClaudeCli
    from oncall_copilot.brain.usage import UsageLog
    rp = _Replayer(settings, ROOT, ClaudeCli(settings.claude.cli, UsageLog(tmp_path / "u.jsonl")), "fast")
    rp.segs = [Segment("client", 0, 2, "my sync is broken")]
    rp._request_deep()  # must not raise
    rp.deep.wait(30)
    rp.guide.end()
    assert calls["n"] == 1


def _wav_pair(tmp_path):
    from tests.fakes.fake_speech import tone_wav
    client = tone_wav(tmp_path / "c.wav", [(0.3, 2.5), (0.0, 1.0), (0.4, 2.5), (0.0, 1.5)])
    eng = tone_wav(tmp_path / "e.wav", [(0.0, 2.8), (0.6, 2.5), (0.0, 1.5)])
    return client, eng


ENGINE_LINES = {0.3: "my sync has been failing since this morning",
                0.4: "it says the folder is locked by another process",
                0.6: "let me check the logs on your account now"}


def test_transcribe_wavs_uses_streaming_engine(tmp_path, monkeypatch):
    from oncall_copilot.replay import cli as rcli
    from tests.fakes.audio import EnergyDetector
    from tests.fakes.fake_speech import ScriptedEngine

    monkeypatch.setattr(rcli, "SileroDetector", lambda _t: EnergyDetector())
    client, eng = _wav_pair(tmp_path)
    segs = rcli.transcribe_wavs(client, eng, load_settings(ROOT), ScriptedEngine(ENGINE_LINES))
    assert [(g.speaker, g.text) for g in segs if g.speaker == "client"] == [
        ("client", ENGINE_LINES[0.3]), ("client", ENGINE_LINES[0.4])]
    assert [g.text for g in segs if g.speaker == "engineer"] == [ENGINE_LINES[0.6]]
    client_segs = [g for g in segs if g.speaker == "client"]
    assert client_segs[0].end <= client_segs[1].start + 0.1


def test_wav_replay_runs_through_streaming_engine(settings, tmp_path, monkeypatch):
    from oncall_copilot.replay import cli as rcli
    from tests.fakes.audio import EnergyDetector
    from tests.fakes.fake_speech import ScriptedEngine

    monkeypatch.setattr(rcli, "SileroDetector", lambda _t: EnergyDetector())
    monkeypatch.setattr(rcli, "ensure_speech_model", lambda _s: None)  # no download in tests
    monkeypatch.setattr(rcli, "make_engine", lambda _s: ScriptedEngine(ENGINE_LINES))
    client, eng = _wav_pair(tmp_path)
    out = run_replay([client, eng], settings, "fast", None, tmp_path / "out", root=ROOT)
    assert "Lines: 3" in out.read_text(encoding="utf-8")


def test_replay_presses_answer_when_gate_ready(settings, tmp_path):
    assert settings.gates.auto_answer is False
    rows = [{"t": 0.0, "speaker": "client", "text": "My sync keeps failing since this morning, what should I do?"},
            {"t": 30.0, "speaker": "client", "text": "It says the folder is locked by another process, is that normal?"}]
    p = tmp_path / "two.json"
    p.write_text(json.dumps(rows), encoding="utf-8")
    text = run_replay(p, settings, "fast", None, tmp_path / "out", root=ROOT).read_text(encoding="utf-8")
    assert len(re.findall(r"^\[\d\d:\d\d\] SAY: ", text, re.M)) == 2


def test_replay_gate_uses_settings(settings, tmp_path):
    from oncall_copilot.replay.cli import _Replayer
    from oncall_copilot.brain.claude_cli import ClaudeCli
    from oncall_copilot.brain.usage import UsageLog
    settings.gates.min_words = 3
    settings.gates.backchannels = ["roger that"]
    rp = _Replayer(settings, ROOT, ClaudeCli(settings.claude.cli, UsageLog(tmp_path / "u.jsonl")),
                   "fast")
    try:
        assert rp.gate._min_words == 3 and rp.gate._phrases == ("roger that",)
    finally:
        rp.guide.end()


def test_replay_forwards_deep_result_to_live_guide(settings, tmp_path):
    from oncall_copilot.replay.cli import _Replayer
    from oncall_copilot.brain.claude_cli import ClaudeCli
    from oncall_copilot.brain.schemas import DeepReply
    from oncall_copilot.brain.usage import UsageLog
    rp = _Replayer(settings, ROOT, ClaudeCli(settings.claude.cli, UsageLog(tmp_path / "u.jsonl")),
                   "fast")
    try:
        noted = []
        rp.guide.note_deep = noted.append
        r = DeepReply(hypotheses=[{"text": "Stale cache"}], next_steps=["Clear it"])
        rp._on_deep_done(r)
        assert noted == [r] and rp.cs.state.next_steps == ["Clear it"]
    finally:
        rp.guide.end()


def test_needs_deeper_is_a_hint_not_an_automatic_sonnet_call(settings, tmp_path, monkeypatch):
    """Same as the app: needs_deeper only suggests Think deeper; Sonnet never auto-starts."""
    from oncall_copilot.replay import cli as rcli
    payload = json.loads(PAYLOAD)
    payload["needs_deeper"] = True
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "json:" + json.dumps(payload))
    requested = []
    monkeypatch.setattr(rcli.DeepAnalyzer, "request", lambda self, *a, **k: requested.append(a))
    text = run_replay(_script(tmp_path), settings, "fast", None, tmp_path / "out",
                      root=ROOT).read_text(encoding="utf-8")
    assert requested == []
    assert re.search(r"^\[\d\d:\d\d\] HINT: Claude suggests: Think deeper$", text, re.M)


def test_transcribe_wavs_fetches_the_model_before_building_the_engine(tmp_path, monkeypatch):
    from oncall_copilot.replay import cli as rcli
    from tests.fakes.audio import EnergyDetector
    from tests.fakes.fake_speech import ScriptedEngine

    order = []
    monkeypatch.setattr(rcli, "SileroDetector", lambda _t: EnergyDetector())
    monkeypatch.setattr(rcli, "ensure_speech_model", lambda _s: order.append("ensure"))
    monkeypatch.setattr(rcli, "make_engine",
                        lambda _s: order.append("make") or ScriptedEngine(ENGINE_LINES))
    client, eng = _wav_pair(tmp_path)
    rcli.transcribe_wavs(client, eng, load_settings(ROOT))
    assert order == ["ensure", "make"]
