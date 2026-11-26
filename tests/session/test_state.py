from oncall_copilot.brain.schemas import DeepReply, LiveReply, NextAction
from oncall_copilot.session.models import CaseState


def test_merge_live_dedupes_facts():
    s = CaseState(facts=["prod only"])
    s.merge_live(LiveReply(chg=1, facts=["Prod only", "since Monday", "since monday"], type="troubleshooting"))
    assert s.facts == ["prod only", "since Monday"] and s.call_type == "troubleshooting"


def test_merge_live_chg0_still_merges_facts_and_keeps_type():
    s = CaseState(call_type="status_check")
    s.merge_live(LiveReply(chg=0, facts=["a"]))
    assert s.facts == ["a"] and s.call_type == "status_check"


def test_merge_live_next_ask_goes_to_open_questions_and_alt():
    s = CaseState()
    s.merge_live(LiveReply(chg=1, next=NextAction(kind="ask", text="When did it start?", src="general"),
                           alt=["Every user?"]))
    assert "When did it start?" in s.open_questions and "Every user?" in s.open_questions
    s.mark_asked("when did it start?")
    assert "When did it start?" not in s.open_questions and s.asked == ["when did it start?"]
    s.mark_asked("When did it start?")
    assert len(s.asked) == 1


def test_merge_live_does_not_reopen_asked():
    s = CaseState(asked=["Every user?"])
    s.merge_live(LiveReply(chg=1, alt=["every user?"]))
    assert s.open_questions == []


def test_merge_deep_replaces_hypotheses():
    s = CaseState(hypotheses=[{"text": "old"}], steps_done=["x"])
    s.merge_deep(DeepReply(hypotheses=[{"text": "new", "likelihood": "high", "evidence": "e", "src": "general"}],
                           next_steps=["restart"], ruled_out=["dns"]))
    assert [h["text"] for h in s.hypotheses] == ["new"]
    assert s.steps_done == ["x"]
