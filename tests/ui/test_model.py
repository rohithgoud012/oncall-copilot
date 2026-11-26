from oncall_copilot.brain.health import HealthStatus, Level
from oncall_copilot.session.models import Segment
from oncall_copilot.ui.model import PanelModel

KEYS = {"mode", "status", "timer_s", "say", "next", "cue", "drawer_open", "drawer",
        "transcript_only", "post"}


def test_idle_view():
    v = PanelModel().to_view()
    assert set(v) == KEYS
    assert v["mode"] == "idle"
    assert v["say"] == ""
    assert v["drawer_open"] is False
    assert v["cue"] is None
    assert set(v["drawer"]) == {"alt", "troubleshooting", "facts", "transcript"}
    assert set(v["next"]) == {"kind", "text", "kb"}
    assert set(v["post"]) == {"summary", "next_steps", "email", "ticket_note"}


def test_status_text_only_when_not_green():
    m = PanelModel()
    m.set_health(HealthStatus(Level.GREEN, "Connected"))
    assert m.to_view()["status"] == {"level": "green", "text": ""}
    m.set_health(HealthStatus(Level.RED, "Not signed in to Claude", "Run `claude auth login`"))
    assert m.to_view()["status"] == {"level": "red", "text": "Not signed in to Claude"}


def test_red_health_start_is_transcript_only():
    m = PanelModel()
    m.set_health(HealthStatus(Level.RED, "Claude CLI not found"))
    m.start_call()
    v = m.to_view()
    assert v["mode"] == "live" and v["transcript_only"] is True
    g = PanelModel()
    g.set_health(HealthStatus(Level.GREEN, "Connected"))
    g.start_call()
    assert g.to_view()["transcript_only"] is False


def test_segments_go_to_drawer_transcript_only():
    m = PanelModel()
    m.start_call()
    m.add_segment(Segment("client", 0.0, 1.0, "sync is failing"))
    m.add_segment(Segment("engineer", 1.0, 2.0, "checking now"))
    v = m.to_view()
    assert v["drawer"]["transcript"] == [
        {"speaker": "client", "text": "sync is failing"},
        {"speaker": "engineer", "text": "checking now"}]
    top = {k: val for k, val in v.items() if k != "drawer"}
    assert "sync is failing" not in repr(top) and "checking now" not in repr(top)
    assert "transcript" not in top


def test_timer_counts_from_start():
    now = [100.0]
    m = PanelModel(clock=lambda: now[0])
    assert m.to_view()["timer_s"] == 0
    m.start_call()
    now[0] = 165.4
    assert m.to_view()["timer_s"] == 65


def test_cue_drawer_and_end_call():
    m = PanelModel()
    m.start_call()
    m.set_cue("Audio device changed")
    m.toggle_drawer()
    v = m.to_view()
    assert v["cue"] == "Audio device changed" and v["drawer_open"] is True
    m.end_call()
    v = m.to_view()
    assert v["mode"] == "idle" and v["cue"] is None and v["drawer"]["transcript"] == []
    assert v["drawer_open"] is False


def test_subscribers_notified_and_engineer_speaking_flag():
    m = PanelModel()
    seen = []
    m.subscribe(lambda: seen.append(1))
    m.set_engineer_speaking(True)
    m.set_cue("x")
    assert m.engineer_speaking is True
    assert len(seen) == 2
