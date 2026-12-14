from oncall_copilot.brain.health import HealthStatus, Level
from oncall_copilot.brain.live import GuidanceStatus, GuidanceUpdate
from oncall_copilot.brain.schemas import DeepReply, Hypothesis, NextAction
from oncall_copilot.session.models import Segment
from oncall_copilot.brain.activity import ClaudeActivity
from oncall_copilot.brain.claude_cli import Usage
from oncall_copilot.ui.model import PanelModel

KEYS = {"mode", "status", "timer_s", "say", "tech", "next", "cue", "drawer_open", "drawer",
        "transcript_only", "post", "changed", "transcript", "partials", "speaking", "claude",
        "saw", "deeper_hint", "lag_s", "guidance"}


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def clocked():
    c = Clock()
    m = PanelModel(clock=c)
    m.start_call()
    return m, c


def test_idle_view():
    v = PanelModel().to_view()
    assert set(v) == KEYS
    assert v["mode"] == "idle"
    assert v["say"] == ""
    assert v["drawer_open"] is False
    assert v["cue"] is None
    assert set(v["drawer"]) == {"alt", "troubleshooting", "facts"}
    assert set(v["next"]) == {"kind", "text", "kb"}
    assert set(v["post"]) == {"summary", "next_steps", "email", "ticket_note", "report_pending", "writing"}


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


def test_segments_go_to_top_level_transcript_only():
    m = PanelModel()
    m.start_call()
    m.add_segment(Segment("client", 0.0, 1.0, "sync is failing"))
    m.add_segment(Segment("engineer", 1.0, 2.0, "checking now"))
    v = m.to_view()
    assert v["transcript"] == [
        {"speaker": "client", "text": "sync is failing", "sent": False},
        {"speaker": "engineer", "text": "checking now", "sent": False}]
    assert "sync is failing" not in repr(v["drawer"])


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
    assert v["mode"] == "idle" and v["cue"] is None and v["transcript"] == []
    assert v["drawer_open"] is False


def test_subscribers_notified_and_engineer_speaking_flag():
    m = PanelModel()
    seen = []
    m.subscribe(lambda: seen.append(1))
    m.set_speaking("engineer", True)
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


def test_guidance_not_held_while_engineer_speaks():
    m = live_model()
    m.set_speaking("engineer", True)
    assert m.engineer_speaking is True
    m.apply_guidance(upd(say="first"))
    v = m.to_view()
    assert v["say"] == "first" and v["next"] == {"kind": "ask", "text": "Get the exact error", "kb": False}
    m.apply_deep(DeepReply(hypotheses=[Hypothesis(text="Stale OST")], next_steps=[], ruled_out=[]))
    assert m.to_view()["drawer"]["troubleshooting"]["likely"] == "Stale OST"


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


def test_partial_shown_then_cleared_by_final():
    m = live_model()
    m.set_partial("client", "there is a")
    assert m.to_view()["partials"]["client"] == "there is a"
    m.add_segment(Segment("client", 0, 1, "There is a red icon"))
    v = m.to_view()
    assert v["partials"]["client"] == ""
    assert v["transcript"][-1] == {"speaker": "client", "text": "There is a red icon", "sent": False}


def test_mark_sent_marks_prefix_only():
    m = live_model()
    for i in range(3):
        m.add_segment(Segment("client", i, i + 1, f"line {i}"))
    assert m.transcript_len() == 3
    m.mark_sent(2)
    assert [t["sent"] for t in m.to_view()["transcript"]] == [True, True, False]


def test_speaking_flags():
    m = live_model()
    m.set_speaking("client", True)
    assert m.to_view()["speaking"] == {"client": True, "engineer": False}
    m.set_speaking("engineer", True)
    assert m.to_view()["speaking"] == {"client": True, "engineer": True}
    assert m.engineer_speaking is True


def test_answer_start_shows_busy_and_saw_text():
    m, c = clocked()
    m.claude_activity(ClaudeActivity("answer", "start", "haiku", sent="C: hi\n[HELP]"))
    c.t += 1.2
    v = m.to_view()
    assert v["claude"]["busy"] == [{"kind": "answer", "model": "haiku", "elapsed_s": 1.2}]
    assert v["saw"]["text"] == "C: hi\n[HELP]" and v["saw"]["input_tokens"] == 0
    assert v["saw"]["kind"] == "answer"  # the panel matches it against claude.busy


def test_answer_end_fills_tokens_and_last():
    m, c = clocked()
    m.claude_activity(ClaudeActivity("answer", "start", "haiku", sent="x"))
    m.claude_activity(ClaudeActivity("answer", "end", "haiku", ok=True, usage=Usage(
        input_tokens=2, cache_read=3000, cache_creation=400, output_tokens=180, wall_ms=1400)))
    v = m.to_view()
    assert v["claude"]["busy"] == [] and v["claude"]["last"] == {"kind": "answer", "ok": True, "wall_s": 1.4}
    assert (v["saw"]["input_tokens"], v["saw"]["cached_tokens"], v["saw"]["output_tokens"]) == (3402, 3000, 180)
    assert v["saw"]["model"] == "haiku" and v["saw"]["wall_s"] == 1.4


def test_failed_call_stops_spinner_and_reports_error():
    m, c = clocked()
    m.claude_activity(ClaudeActivity("answer", "start", "haiku", sent="x"))
    m.claude_activity(ClaudeActivity("answer", "end", "haiku", ok=False))
    v = m.to_view()
    assert v["claude"]["busy"] == [] and v["claude"]["last"]["ok"] is False


def test_two_kinds_in_flight_oldest_first_end_removes_own():
    m, c = clocked()
    m.claude_activity(ClaudeActivity("answer", "start", "haiku", sent="a"))
    c.t += 1
    m.claude_activity(ClaudeActivity("deep", "start", "sonnet", sent="d"))
    assert [b["kind"] for b in m.to_view()["claude"]["busy"]] == ["answer", "deep"]
    m.claude_activity(ClaudeActivity("answer", "end", "haiku"))
    assert [b["kind"] for b in m.to_view()["claude"]["busy"]] == ["deep"]


def test_saw_only_takes_tokens_from_its_own_call():
    m, c = clocked()
    m.claude_activity(ClaudeActivity("answer", "start", "haiku", sent="a"))
    m.claude_activity(ClaudeActivity("deep", "start", "sonnet", sent="d"))
    m.claude_activity(ClaudeActivity("deep", "end", "sonnet", usage=Usage(
        input_tokens=5, cache_read=10, output_tokens=7, wall_ms=9000)))
    m.claude_activity(ClaudeActivity("answer", "end", "haiku", usage=Usage(
        input_tokens=1, cache_read=2, output_tokens=3, wall_ms=1000)))
    s = m.to_view()["saw"]
    assert (s["text"], s["model"], s["input_tokens"], s["output_tokens"], s["wall_s"]) == ("d", "sonnet", 15, 7, 9.0)


def test_connect_activity_does_not_touch_saw():
    m, c = clocked()
    m.claude_activity(ClaudeActivity("connect", "start", "haiku"))
    v = m.to_view()
    assert v["claude"]["busy"][0]["kind"] == "connect" and v["saw"] is None


def test_end_call_clears_spinner_and_late_end_ignored():
    m, c = clocked()
    m.claude_activity(ClaudeActivity("answer", "start", "haiku", sent="x"))
    m.show_post_call()
    m.claude_activity(ClaudeActivity("answer", "end", "haiku"))
    m.apply_guidance(upd(say="late"))
    v = m.to_view()
    assert v["claude"] == {"busy": [], "last": None} and v["say"] == "" and v["saw"] is None


def test_deep_start_clears_deeper_hint():
    m, c = clocked()
    m.set_deeper_hint(True)
    assert m.to_view()["deeper_hint"] is True
    m.claude_activity(ClaudeActivity("deep", "start", "sonnet", sent="d"))
    assert m.to_view()["deeper_hint"] is False


def test_resets_on_start_call():
    m, c = clocked()
    m.set_partial("client", "x")
    m.set_deeper_hint(True)
    m.set_lag(3.0)
    m.set_speaking("client", True)
    m.claude_activity(ClaudeActivity("answer", "start", "haiku", sent="x"))
    m.start_call()
    v = m.to_view()
    assert v["partials"] == {"client": "", "engineer": ""} and v["deeper_hint"] is False
    assert v["lag_s"] == 0.0 and v["saw"] is None and v["claude"]["busy"] == []
    assert v["speaking"] == {"client": False, "engineer": False}


def test_post_writing_flag():
    from oncall_copilot.brain.schemas import Report
    from tests.brain.test_report import REPORT
    m = live_model()
    assert m.to_view()["post"]["writing"] is False
    m.show_post_call()
    assert m.to_view()["post"]["writing"] is True
    m.set_report(Report.model_validate(REPORT))
    assert m.to_view()["post"]["writing"] is False
    m.set_report_pending(False)
    assert m.to_view()["post"]["writing"] is True


def test_lag_rerenders_only_when_displayed_value_changes():
    m = live_model()
    seen = []
    m.subscribe(lambda: seen.append(1))
    m.set_lag(1.0)  # still under 2 s: nothing to show
    assert seen == []
    m.set_lag(2.4)  # crosses 2 s
    assert len(seen) == 1
    m.set_lag(2.6)  # displayed 2 -> 3
    assert len(seen) == 2
    m.set_lag(2.7)  # displayed 3 -> 3
    assert len(seen) == 2 and m.to_view()["lag_s"] == 2.7
    m.set_lag(3.6)
    assert len(seen) == 3
    m.set_lag(0.0)  # recovery
    assert len(seen) == 4 and m.to_view()["lag_s"] == 0.0


def test_notice_default_lifetime_is_short():
    now = [0.0]
    m = PanelModel(clock=lambda: now[0])
    m.start_call()
    m.set_notice("Audio device changed")
    now[0] = 4.0
    assert m.to_view()["cue"] == "Audio device changed"
    now[0] = 6.0
    assert m.to_view()["cue"] is None


def test_guidance_key_on_off_paused():
    m = live_model()
    assert m.to_view()["guidance"] == "on"
    m.apply_status(GuidanceStatus(True, "Guidance paused"))
    assert m.to_view()["guidance"] == "paused"
    m.apply_status(GuidanceStatus(False, ""))
    assert m.to_view()["guidance"] == "on"
    m.apply_status(GuidanceStatus(True, "Guidance paused"))
    m.start_call()  # a new call starts with guidance on again
    assert m.to_view()["guidance"] == "on"
    m.set_transcript_only(True)  # no guide at all: transcript-only call
    assert m.to_view()["guidance"] == "off"


def test_tech_line_shows_and_clears_with_the_call():
    m = live_model()
    m.apply_guidance(GuidanceUpdate(say="Is the light on?", next=None, cue=None,
                                    tech="L1: show interfaces brief"))
    v = m.to_view()
    assert v["tech"] == "L1: show interfaces brief" and "tech" in v["changed"]
    m.apply_guidance(upd(say="Next?"))
    assert m.to_view()["tech"] == "L1: show interfaces brief"
