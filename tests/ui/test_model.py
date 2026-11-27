from oncall_copilot.brain.health import HealthStatus, Level
from oncall_copilot.brain.live import GuidanceStatus, GuidanceUpdate
from oncall_copilot.brain.schemas import DeepReply, Hypothesis, NextAction
from oncall_copilot.session.models import Segment
from oncall_copilot.ui.model import PanelModel

KEYS = {"mode", "status", "timer_s", "say", "next", "cue", "drawer_open", "drawer",
        "transcript_only", "post", "changed"}


def test_idle_view():
    v = PanelModel().to_view()
    assert set(v) == KEYS
    assert v["mode"] == "idle"
    assert v["say"] == ""
    assert v["drawer_open"] is False
    assert v["cue"] is None
    assert set(v["drawer"]) == {"alt", "troubleshooting", "facts", "transcript"}
    assert set(v["next"]) == {"kind", "text", "kb"}
    assert set(v["post"]) == {"summary", "next_steps", "email", "ticket_note", "report_pending"}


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


def upd(say="Could you share the error text?", nxt=("ask", "Get the exact error"), cue=None,
        alt=(), facts=(), kb=False):
    return GuidanceUpdate(say=say, next=NextAction(kind=nxt[0], text=nxt[1]) if nxt else None,
                          cue=cue, alt=list(alt), facts=list(facts), kb=kb)


def live_model():
    m = PanelModel()
    m.start_call()
    return m


def test_guidance_frozen_while_engineer_speaking():
    m = live_model()
    m.set_engineer_speaking(True)
    m.apply_guidance(upd(say="first"))
    assert m.to_view()["say"] == ""
    m.set_engineer_speaking(False)
    v = m.to_view()
    assert v["say"] == "first" and v["next"] == {"kind": "ask", "text": "Get the exact error", "kb": False}


def test_only_latest_pending_update_applied():
    m = live_model()
    m.set_engineer_speaking(True)
    m.apply_guidance(upd(say="one"))
    m.apply_guidance(upd(say="two"))
    m.set_engineer_speaking(False)
    assert m.to_view()["say"] == "two"


def test_main_view_minimal():
    m = live_model()
    m.apply_guidance(upd(alt=["Which version?"], facts=["Outlook 2019"]))
    v = m.to_view()
    assert v["say"] and v["next"]["text"] and v["cue"] is None
    top = {k: val for k, val in v.items() if k != "drawer"}
    assert "Which version?" not in repr(top) and "Outlook 2019" not in repr(top)
    assert v["drawer"]["alt"] == ["Which version?"] and v["drawer"]["facts"] == ["Outlook 2019"]
    m.apply_guidance(upd(cue="Client is frustrated"))
    assert m.to_view()["cue"] == "Client is frustrated"


def test_kb_badge():
    m = live_model()
    m.apply_guidance(upd(kb=True))
    assert m.to_view()["next"]["kb"] is True
    m.apply_guidance(upd(kb=False))
    assert m.to_view()["next"]["kb"] is False


def test_deep_fills_drawer_troubleshooting():
    m = live_model()
    m.apply_deep(DeepReply(hypotheses=[Hypothesis(text="Stale OST cache")],
                           next_steps=["Rebuild the OST"], ruled_out=["Licence"]))
    ts = m.to_view()["drawer"]["troubleshooting"]
    assert ts["likely"] == "Stale OST cache"
    assert ts["steps"] == ["Rebuild the OST"] and ts["done"] == ["Licence"]
    assert m.to_view()["say"] == ""


def test_paused_status_uses_cue_line():
    m = live_model()
    m.apply_guidance(upd(cue="guidance cue"))
    m.apply_status(GuidanceStatus(True, "Guidance paused"))
    assert m.to_view()["cue"] == "Guidance paused"
    m.apply_status(GuidanceStatus(False, ""))
    assert m.to_view()["cue"] == "guidance cue"


def test_changed_flag_for_highlight():
    m = live_model()
    assert m.to_view()["changed"] == []
    m.apply_guidance(upd(say="A", nxt=("ask", "Q1")))
    assert m.to_view()["changed"] == ["say", "next"]
    m.apply_guidance(upd(say="B", nxt=("ask", "Q1")))
    assert m.to_view()["changed"] == ["say"]


def test_mark_asked_removes_alt_and_end_call_clears_guidance():
    m = live_model()
    m.apply_guidance(upd(alt=["Which version?", "Since when?"]))
    m.mark_asked("Which version?")
    assert m.to_view()["drawer"]["alt"] == ["Since when?"]
    m.end_call()
    v = m.to_view()
    assert v["say"] == "" and v["drawer"]["alt"] == [] and v["changed"] == []
    m.apply_guidance(upd(say="late"))  # late result after the call: ignored
    assert m.to_view()["say"] == ""


def test_post_call_view_lifecycle():
    from oncall_copilot.brain.schemas import Report
    from tests.brain.test_report import REPORT
    m = PanelModel()
    m.start_call()
    m.show_post_call()
    v = m.to_view()
    assert v["mode"] == "post_call" and v["post"]["summary"] == "Writing report..."
    assert v["post"]["report_pending"] is False
    m.set_report(Report.model_validate(REPORT))
    p = m.to_view()["post"]
    assert p["summary"].count("\n") == 1 and p["email"] and p["ticket_note"]
    assert p["next_steps"] == [{"text": "Confirm login with two users", "owner": "client"}]
    m.set_report_pending()
    assert m.to_view()["post"]["report_pending"] is True
    m.end_call()
    assert m.to_view()["mode"] == "idle" and m.to_view()["post"]["email"] == ""


def test_device_notice_clears_itself_and_guidance_cue_returns():
    import threading
    now = [100.0]
    m = PanelModel(clock=lambda: now[0])
    m.start_call()
    m.apply_guidance(upd(cue="Client is frustrated"))
    rendered = threading.Event()
    m.set_notice("Audio device changed", ttl_s=0.1)
    m.subscribe(rendered.set)
    assert m.to_view()["cue"] == "Audio device changed"
    now[0] += 0.2
    assert m.to_view()["cue"] == "Client is frustrated"  # not stuck for the rest of the call
    assert rendered.wait(2)  # a re-render is pushed when the notice expires


def test_notice_default_lifetime_is_short():
    now = [0.0]
    m = PanelModel(clock=lambda: now[0])
    m.start_call()
    m.set_notice("Audio device changed")
    now[0] = 4.0
    assert m.to_view()["cue"] == "Audio device changed"
    now[0] = 6.0
    assert m.to_view()["cue"] is None
